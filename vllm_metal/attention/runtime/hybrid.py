# SPDX-License-Identifier: Apache-2.0
"""Paged attention and state-family execution for hybrid models.

The family plan supplies layer roles and wrappers. vLLM supplies the shared
physical allocation and scheduler-owned block IDs for both state and KV.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec, MLAAttentionSpec

from vllm_metal import envs
from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.mla_cache import MLAPagedLatentCache
from vllm_metal.attention.caches.qsa_cache import QSAAttentionSpec, QSAIndexerCache
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.caches.storage import KVCacheStorage
from vllm_metal.attention.context import PagedAttentionContext
from vllm_metal.attention.impls.mla import (
    MLAPagedAttentionWrapper,
    is_mla_attention,
)
from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper, is_qsa_attention
from vllm_metal.attention.impls.sdpa import is_sdpa
from vllm_metal.attention.impls.sdpa_wrapper import (
    SDPAPagedAttentionWrapper,
)
from vllm_metal.attention.patching import DEFAULT_ATTN_ATTR_NAMES, walk_and_wrap
from vllm_metal.attention.runtime.base import PagedAttentionRuntimeBase
from vllm_metal.attention.runtime.hybrid_plan import (
    HybridRuntimePlan,
    QSAIndexerGeometry,
    StateKindPlan,
)
from vllm_metal.attention.runtime.mla import log_mla_decode_path
from vllm_metal.attention.state import AlignStateManager

logger = init_logger(__name__)

# mlx-vlm's Qwen4 model runs these quantized projections with per-row
# singleton arithmetic whenever a step has several rows, so its own
# speculative verification sees decode-identical logits. Paged verification
# here is lossless by rejection sampling, so the batched projection is enough.
ROW_INVARIANT_PROJECTIONS = ("block_inject_weight", "shared_expert_gate")


class BatchedProjection(nn.Module):
    """Hold a quantized projection so mlx-vlm calls it as an ordinary batch.

    mlx-vlm's ``singleton_quantized_linear`` only handles its quantized-linear
    types and otherwise falls back to ``linear(x)``; this wrapper is not one.
    """

    def __init__(self, inner: nn.Module) -> None:
        super().__init__()
        self.inner = inner

    def __call__(self, x: mx.array) -> mx.array:
        return self.inner(x)


def batch_row_invariant_projections(model: nn.Module) -> int:
    """Wrap Qwen4's row-invariant projections in ``model``; return how many."""
    if not envs.VLLM_METAL_QWEN4_BATCHED_PROJECTIONS or not isinstance(
        model, nn.Module
    ):
        return 0
    targets = [
        (module, name)
        for _, module in model.named_modules()
        for name in ROW_INVARIANT_PROJECTIONS
        if name in module and isinstance(module[name], nn.QuantizedLinear)
    ]
    for module, name in targets:
        module[name] = BatchedProjection(module[name])
    return len(targets)


# Below this many parameters the per-layer hand-off costs more than the overlap
# saves (Qwen3.5-0.8B loses about 8%); above it the overlap is a clear gain.
_ASYNC_LAYER_EVAL_MIN_PARAMS = 3_000_000_000


def _parameter_count(tree: object) -> int:
    """Number of stored values in a nested parameter tree."""
    if isinstance(tree, dict):
        return sum(_parameter_count(value) for value in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(_parameter_count(value) for value in tree)
    return int(getattr(tree, "size", 0))


def _async_layer_eval_enabled(text_model: Any) -> bool:
    setting = envs.VLLM_METAL_ASYNC_LAYER_EVAL
    if setting == "1":
        return True
    if setting == "0":
        return False
    # ``parameters()`` is a nested tree of dicts; quantized weights count by
    # their packed size, which is good enough for a size threshold.
    parameters = _parameter_count(text_model.parameters())
    return parameters >= _ASYNC_LAYER_EVAL_MIN_PARAMS


def install_async_layer_eval(text_model: Any) -> int:
    """Evaluate each decoder layer's output as soon as it is built.

    MLX evaluates lazily: a forward pass first spends CPU time building the
    graph for every layer, then runs it on the GPU, with nothing overlapping.
    Submitting each layer's outputs for evaluation as soon as they are built
    lets the GPU run layer N while the CPU builds layer N+1. Results are
    unchanged: the same kernels run in the same order. Returns how many layers
    were changed (each keeps its class's behaviour through a subclass, so the
    model's attributes are untouched).
    """
    if not isinstance(text_model, nn.Module) or not _async_layer_eval_enabled(
        text_model
    ):
        return 0
    layers = getattr(getattr(text_model, "model", None), "layers", None)
    if not isinstance(layers, list):
        return 0

    def wrap(cls: type) -> type:
        call = cls.__call__

        def async_call(self: Any, *args: Any, **kwargs: Any):
            out = call(self, *args, **kwargs)
            outs = out if isinstance(out, (tuple, list)) else (out,)
            mx.async_eval(*[o for o in outs if isinstance(o, mx.array)])
            return out

        return type(
            cls.__name__, (cls,), {"__call__": async_call, "_metal_async_eval": True}
        )

    count = 0
    for layer in layers:
        cls = type(layer)
        if getattr(cls, "_metal_async_eval", False):
            continue
        layer.__class__ = wrap(cls)
        count += 1
    return count


def check_qsa_checkpoint_alignment(
    state_block_size: int, qsa_indexer: QSAIndexerGeometry
) -> None:
    """Require state checkpoints to fall where QSA keeps no open group.

    QSA keeps the raw keys of the current, not-yet-compressed group of
    ``compress_ratio`` positions outside the align-mode state slabs. Prefix
    caching restores a request from a checkpoint at a state-block boundary,
    so that boundary must be a multiple of the compression ratio: then no
    open group exists there and nothing outside the slabs needs restoring.
    """
    if state_block_size % qsa_indexer.compress_ratio:
        raise NotImplementedError(
            "Prefix caching with QSA needs the hybrid state block size "
            f"({state_block_size}) to be a multiple of the QSA compression "
            f"ratio ({qsa_indexer.compress_ratio}); state checkpoints would "
            "otherwise split an open index group."
        )


class HybridPagedAttentionRuntime(PagedAttentionRuntimeBase):
    """Execute attention and state layers through their registered wrappers."""

    def __init__(
        self,
        *,
        hybrid_plan: HybridRuntimePlan,
        dtype: mx.Dtype,
        prefix_caching: bool = False,
    ) -> None:
        self._hybrid_plan = hybrid_plan
        self._dtype = dtype
        self._prefix_caching = prefix_caching
        state_family = self._hybrid_plan.family
        if prefix_caching and not state_family.supports_prefix_caching:
            raise NotImplementedError(
                "hybrid paged attention does not support prefix caching for "
                f"the {state_family.label!r} state family"
            )
        self._cache = None
        self._mla_wrappers: list[MLAPagedAttentionWrapper] = []
        self._qsa: tuple[QSAIndexerCache, QSAIndexerGeometry] | None = None
        self._state_caches: tuple[PagedStateCache, ...] = ()
        self._state_manager: AlignStateManager | None = None
        self._scheduler_group_indices: tuple[int, ...] = ()
        self._group_block_sizes: tuple[int, ...] = ()
        self._storage: KVCacheStorage | None = None

    @property
    def storage(self) -> KVCacheStorage:
        if self._storage is None:
            raise RuntimeError("Shared KV storage has not been initialized")
        return self._storage

    def initialize_from_config(self, config: KVCacheConfig) -> None:
        """Use the upstream allocation for both KV and recurrent state."""
        self._storage = KVCacheStorage(config)
        layer_plan = self._hybrid_plan.layers
        state_kinds = self._hybrid_plan.state_kinds
        attention_names = [
            f"layers.{i}.self_attn" for i in layer_plan.attention_indices
        ]
        state_names = [name for kind in state_kinds for name in kind.layer_names]
        attention_specs = [self.storage.specs[name] for name in attention_names]
        mla_layers = [isinstance(spec, MLAAttentionSpec) for spec in attention_specs]
        if all(mla_layers):
            self._cache = MLAPagedLatentCache.from_upstream(
                self.storage, attention_names
            )
        elif any(mla_layers):
            raise NotImplementedError(
                "hybrid models mixing MLA and standard attention are not supported"
            )
        else:
            self._cache = MetalPagedKVCache.from_upstream(
                self.storage, attention_names, dtype=self._dtype
            )
        qsa_indexer = self._hybrid_plan.qsa_indexer
        if qsa_indexer is not None and all(
            isinstance(spec, QSAAttentionSpec) for spec in attention_specs
        ):
            self._qsa = (
                QSAIndexerCache.from_upstream(self.storage, attention_names),
                qsa_indexer,
            )
        self._scheduler_group_indices = tuple(
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(name in attention_names for name in group.layer_names)
        )
        self._group_block_sizes = tuple(
            config.kv_cache_groups[i].block_size for i in self._scheduler_group_indices
        )
        self._state_group_indices = tuple(
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(name in state_names for name in group.layer_names)
        )
        # Ordinals count every state group, because all kinds read their
        # slots from the one per-group mapping the state manager publishes.
        group_ordinal = {
            name: ordinal
            for ordinal, group_id in enumerate(self._state_group_indices)
            for name in config.kv_cache_groups[group_id].layer_names
        }
        self._state_caches = tuple(
            PagedStateCache(
                self.storage.state_views(kind.layer_names),
                [group_ordinal[name] for name in kind.layer_names],
            )
            for kind in state_kinds
        )
        state_spec = self.storage.specs[state_names[0]]
        assert isinstance(state_spec, MambaSpec)
        if self._prefix_caching and self._qsa is not None:
            check_qsa_checkpoint_alignment(state_spec.block_size, self._qsa[1])
        self._state_manager = AlignStateManager(
            self._state_caches,
            state_spec.block_size,
            prefix_caching=self._prefix_caching,
        )
        logger.info(
            "Hybrid shared cache: %d blocks, %.2f GiB backing for KV and state",
            config.num_blocks,
            self.storage.nbytes / (1 << 30),
        )

    def kv_scheduler_group_indices(self) -> tuple[int, ...]:
        """Return scheduler KV groups consumed by attention layers."""
        self._require_initialized("kv_scheduler_group_indices")
        return self._scheduler_group_indices

    def kv_group_block_sizes(self) -> tuple[int, ...]:
        """Return attention scheduler group page sizes."""
        self._require_initialized("kv_group_block_sizes")
        return self._group_block_sizes

    def patch_model(self, model: nn.Module) -> int:
        attention_cache = self._require_initialized("patch_model")
        layer_plan = self._hybrid_plan.layers
        state_kinds = self._hybrid_plan.state_kinds
        mla_wrappers: list[MLAPagedAttentionWrapper] = []

        # Start the GPU on each layer as soon as it is built; nothing below
        # depends on the order in which the model's modules are prepared.
        n_async = install_async_layer_eval(getattr(model, "language_model", model))
        if n_async:
            logger.info(
                "Metal: evaluating %d decoder layers' outputs as they are built.",
                n_async,
            )

        def wrap_attention(layer_idx: int, attn: Any) -> Any:
            cache_idx = layer_plan.attention_cache_index(layer_idx)
            if self._qsa is not None:
                return self._wrap_qsa_attention(
                    layer_idx, cache_idx, attn, attention_cache, *self._qsa
                )
            if isinstance(attention_cache, MLAPagedLatentCache):
                if isinstance(attn, MLAPagedAttentionWrapper):
                    attn.rebind_cache(attention_cache, cache_idx=cache_idx)
                elif is_mla_attention(attn):
                    attn = MLAPagedAttentionWrapper(attn, cache_idx, attention_cache)
                else:
                    raise RuntimeError(
                        f"Hybrid patch_model: layer {layer_idx} is an MLA layer in "
                        f"the hybrid plan but {type(attn).__name__} does not expose "
                        "the supported MLA interface."
                    )
                mla_wrappers.append(attn)
                return attn
            if isinstance(attn, SDPAPagedAttentionWrapper):
                attn.rebind_cache(
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
                return attn
            if is_sdpa(attn):
                return SDPAPagedAttentionWrapper(
                    attn,
                    layer_idx,
                    attention_cache,
                    attention_cache.block_size,
                    cache_idx=cache_idx,
                )
            raise RuntimeError(
                f"Hybrid patch_model: layer {layer_idx} is an attention layer in "
                f"the hybrid plan but {type(attn).__name__} is not SDPA."
            )

        # Stateless layers keep their module; only plan-owned layers are probed.
        patched = walk_and_wrap(
            model,
            wrap_attention,
            only_layers=list(layer_plan.attention_indices),
            attr_names=(
                *DEFAULT_ATTN_ATTR_NAMES,
                *(kind.spec.layer_name for kind in state_kinds),
            ),
        )
        for kind, state_cache in zip(state_kinds, self.state_caches, strict=True):
            patched += walk_and_wrap(
                model,
                functools.partial(self._wrap_state_module, kind, state_cache),
                only_layers=list(kind.layer_indices),
                # Own name first for layers hosting several kinds; the defaults
                # still find Bailing's KDA, which sits under ``attention``.
                attr_names=(kind.spec.layer_name, *DEFAULT_ATTN_ATTR_NAMES),
            )
        # mlx-vlm's batch-invariant decode (Qwen4) reads the layer weights
        # directly, so single-token steps would bypass these wrappers.
        text_model: Any = getattr(model, "language_model", model)
        if callable(getattr(text_model, "_batch_invariant_decode", None)):
            text_model._batch_invariant_decode = None

        from vllm_metal.attention.runtime.qwen4_hyper import fuse_hyper_connections

        n_hc = fuse_hyper_connections(text_model)
        if n_hc:
            logger.info("Metal: fused %d Qwen4 hyper-connection blocks.", n_hc)
        n = batch_row_invariant_projections(text_model)
        if n:
            logger.info("Metal: batched %d row-invariant projections.", n)
        self._mla_wrappers = mla_wrappers
        return patched

    def warm_up(self) -> None:
        super().warm_up()
        log_mla_decode_path(self._mla_wrappers)

    def _wrap_qsa_attention(
        self,
        layer_idx: int,
        cache_idx: int,
        attn: Any,
        kv_cache: MetalPagedKVCache,
        qsa_cache: QSAIndexerCache,
        qsa_indexer: QSAIndexerGeometry,
    ) -> Any:
        if isinstance(attn, QSAPagedAttentionWrapper):
            attn.rebind_cache(kv_cache, qsa_cache, cache_idx=cache_idx)
            return attn
        if is_qsa_attention(attn):
            return QSAPagedAttentionWrapper(
                attn,
                cache_idx,
                kv_cache,
                qsa_cache,
                qsa_indexer,
                self._hybrid_plan.layers.num_attention,
            )
        raise RuntimeError(
            f"Hybrid patch_model: layer {layer_idx} is an attention layer in "
            f"the hybrid plan but {type(attn).__name__} is not QSA."
        )

    def _wrap_state_module(
        self,
        kind: StateKindPlan,
        state_cache: PagedStateCache,
        layer_idx: int,
        module: Any,
    ) -> Any:
        cache_idx = kind.layer_indices.index(layer_idx)
        wrapper_cls = kind.spec.wrapper_cls
        if isinstance(module, wrapper_cls):
            module.rebind_state_cache(state_cache, cache_idx=cache_idx)
            return module
        if kind.spec.is_state_module(module):
            return wrapper_cls(module, layer_idx, cache_idx, state_cache)
        raise RuntimeError(
            f"Hybrid patch_model: layer {layer_idx} is a state layer in "
            f"the hybrid plan but {type(module).__name__} is not a "
            f"{self._hybrid_plan.family.label!r} state module."
        )

    @property
    def kv_cache(self) -> MetalPagedKVCache | MLAPagedLatentCache:
        return self._require_initialized("kv_cache")

    @property
    def state_caches(self) -> tuple[PagedStateCache, ...]:
        """Return one state cache per state kind, in plan order."""
        if not self._state_caches:
            raise RuntimeError("state_caches accessed before initialize()")
        return self._state_caches

    @property
    def state_manager(self) -> AlignStateManager:
        if self._state_manager is None:
            raise RuntimeError("state_manager accessed before initialize()")
        return self._state_manager

    def needs_step_context(self) -> bool:
        return True

    @property
    def state_checkpoint_stride(self) -> int | None:
        """Stride of align-mode state checkpoints; None for per-request states."""
        return self.state_manager.checkpoint_stride

    def zero_blocks(self, block_ids: Sequence[int]) -> None:
        for state_cache in self.state_caches:
            state_cache.apply_pending_states(block_ids)
        self.storage.zero_blocks(block_ids)

    def copy_blocks(self, block_copies: Sequence[tuple[int, int]]) -> None:
        """Apply scheduler CoW copies to attention KV and align-mode state."""
        slots = [slot for pair in block_copies for slot in pair]
        for state_cache in self.state_caches:
            state_cache.apply_pending_states(slots)
        self.storage.copy_blocks(block_copies)

    def populate_step_context(
        self,
        *,
        req_ids: list[str],
        ctx: PagedAttentionContext,
        state_block_ids: list[list[list[int]]] | None = None,
        step_positions: list[tuple[int, int]] | None = None,
    ) -> None:
        self.state_manager.populate_step_context(
            req_ids=req_ids,
            ctx=ctx,
            state_block_ids=state_block_ids,
            step_positions=step_positions,
        )

    def extend_forward_eval_outputs(self, outputs: list[mx.array]) -> None:
        self.storage.depend(outputs)
        outputs.extend(self.storage.buffers)
        self.state_manager.extend_forward_eval_outputs(outputs)

    def release_requests(self, req_ids: set[str]) -> None:
        self.state_manager.release_requests(req_ids)

    def materialize_pending_state(self) -> None:
        self.state_manager.materialize_pending_state()

    def release_kv_memory(self) -> None:
        self.state_manager.discard_pending_state()
        self.storage.release()

    def restore_kv_memory(self) -> None:
        self.storage.reallocate()
