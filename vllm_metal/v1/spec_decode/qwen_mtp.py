# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 / Qwen3.6 / Qwen3.8 and Qwen4 native MTP adapters (``method="mtp"``)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import mlx.core as mx
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheSpec

from vllm_metal.attention.caches.kv_cache import MetalPagedKVCache
from vllm_metal.attention.caches.qsa_cache import QSAAttentionSpec, QSAIndexerCache
from vllm_metal.attention.context import OffsetCache
from vllm_metal.attention.impls.qsa import QSAPagedAttentionWrapper
from vllm_metal.attention.runtime.hybrid_plan import QSAIndexerGeometry
from vllm_metal.attention.runtime.sdpa import SDPAPagedAttentionRuntime
from vllm_metal.compiled_mlp import CompiledMLPBlocks
from vllm_metal.hub import HubCache
from vllm_metal.tensor_bridge import MLX_TO_TORCH_DTYPE
from vllm_metal.utils import get_model_download_path
from vllm_metal.v1.spec_decode.target_dependent_ar import TargetDependentARProposer

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

    from vllm_metal.attention.caches.storage import KVCacheStorage
    from vllm_metal.v1.model_runner import MetalModelRunner

logger = init_logger(__name__)

# Keep prefill chunk lengths out of mx.compile's shape cache.
_MAX_COMPILED_ROWS = 16


def _uses_compiled(tensor: mx.array) -> bool:
    return tensor.shape[0] <= _MAX_COMPILED_ROWS and tensor.dtype in (
        mx.float16,
        mx.bfloat16,
    )


# Drafter ``model_type`` values served by these adapters.
QWEN_MTP_MODEL_TYPES = ("qwen3_5_mtp", "qwen4_exp_mtp")


def _draft_model_type(speculative_config: SpeculativeConfig | None) -> Any:
    if getattr(speculative_config, "method", None) != "mtp":
        return None
    draft_model_config = getattr(speculative_config, "draft_model_config", None)
    return getattr(getattr(draft_model_config, "hf_config", None), "model_type", None)


def is_qwen3_5_mtp(speculative_config: SpeculativeConfig | None) -> bool:
    """The Qwen3.5-family head, which the text-only backbone mode serves."""
    return _draft_model_type(speculative_config) == "qwen3_5_mtp"


def is_qwen_mtp(speculative_config: SpeculativeConfig | None) -> bool:
    return _draft_model_type(speculative_config) in QWEN_MTP_MODEL_TYPES


class QwenMTPAdapter:
    name = "Qwen3.5 MTP"

    def __init__(self, drafter: Any) -> None:
        self._drafter = drafter
        text_config = drafter.config.text_config
        self._num_kv_heads = int(text_config.num_key_value_heads)
        self._head_dim = int(text_config.head_dim)
        self._layer_names = tuple(
            f"mtp_layers.{i}.self_attn" for i in range(len(drafter.layers))
        )
        # RoPE shims only: per-request offsets come from the paged context.
        self._offset_caches = [OffsetCache(0) for _ in drafter.layers]
        self._compiled_fuse = mx.compile(self._fuse_inputs)
        self._compiled_greedy = mx.compile(self._greedy_eager)

    def kv_specs(self, block_size: int, dtype: mx.Dtype) -> dict[str, KVCacheSpec]:
        return {
            name: AttentionSpec(
                block_size=block_size,
                num_kv_heads=self._num_kv_heads,
                head_size=self._head_dim,
                dtype=MLX_TO_TORCH_DTYPE[dtype],
            )
            for name in self._layer_names
        }

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        dtype: mx.Dtype,
        block_size: int,
    ) -> int:
        runtime = SDPAPagedAttentionRuntime(block_size=block_size, dtype=dtype)
        runtime.initialize_from_config(
            storage.config, self._layer_names, storage=storage
        )
        runtime.patch_model(self._drafter)
        return runtime.kv_group_block_sizes()[0]

    def _fuse_inputs(self, ids: mx.array, hidden: mx.array) -> mx.array:
        drafter = self._drafter
        token_embed = drafter._input_embed(ids) * drafter._input_embed_scale
        return drafter.fc(
            mx.concatenate(
                [
                    drafter.pre_fc_norm_embedding(token_embed),
                    drafter.pre_fc_norm_hidden(hidden[None]),
                ],
                axis=-1,
            )
        )

    def _greedy_eager(self, logits_hidden: mx.array) -> mx.array:
        return mx.argmax(self._drafter._lm_head_fn(logits_hidden), axis=-1).astype(
            mx.int32
        )

    def forward_step(
        self,
        tokens: mx.array,
        hidden: mx.array,
    ) -> mx.array:
        drafter = self._drafter
        h = (
            self._compiled_fuse(tokens, hidden)
            if _uses_compiled(hidden)
            else self._fuse_inputs(tokens, hidden)
        )
        # Patched SDPA applies causal masking in the Metal kernel; skip mlx-vlm's mask build.
        for layer, layer_cache in zip(drafter.layers, self._offset_caches, strict=True):
            h = layer(h, mask=None, cache=layer_cache, position_ids=None)
        return drafter.norm(h)[0]

    def sample_greedy(self, logits_hidden: mx.array) -> mx.array:
        if _uses_compiled(logits_hidden):
            return self._compiled_greedy(logits_hidden)
        return self._greedy_eager(logits_hidden)

    def profile_warmup(self, tokens: mx.array, max_num_seqs: int) -> None:
        drafter = self._drafter
        embed = drafter._input_embed(tokens) * drafter._input_embed_scale
        num_rows, hidden_size = embed.shape[1], embed.shape[2]
        hidden = mx.zeros((1, num_rows, hidden_size), dtype=embed.dtype)
        positions = mx.arange(num_rows, dtype=mx.int32)[None]
        mx.eval(drafter._forward_hidden(embed, hidden, None, positions))
        rows = mx.zeros((max_num_seqs, hidden_size), dtype=embed.dtype)
        mx.eval(self._greedy_eager(rows))


class Qwen4MTPAdapter(QwenMTPAdapter):
    """Qwen4's hyper-connection MTP head.

    The head reads the target's pre-mixer hyper-connection state (``hc_count``
    streams per token) and the layer's output is fed back as the next step's
    input. ``forward_step`` therefore returns those streams and the greedy
    sample applies the head's mixer before the output projection. Past the
    dense bound the head's attention pages carry QSA index rows, so they use
    the target's page format and attention wrapper.
    """

    name = "Qwen4 MTP"

    def __init__(self, drafter: Any, qsa_indexer: QSAIndexerGeometry | None) -> None:
        super().__init__(drafter)
        self._streams_width = int(drafter.args.hc_count) * int(drafter.args.hidden_size)
        self._qsa_indexer = qsa_indexer

    def kv_specs(self, block_size: int, dtype: mx.Dtype) -> dict[str, KVCacheSpec]:
        if self._qsa_indexer is None:
            return super().kv_specs(block_size, dtype)
        return {
            name: QSAAttentionSpec(
                block_size=block_size,
                num_kv_heads=self._num_kv_heads,
                head_size=self._head_dim,
                dtype=MLX_TO_TORCH_DTYPE[dtype],
                compress_ratio=self._qsa_indexer.compress_ratio,
                index_head_dim=self._qsa_indexer.head_dim,
            )
            for name in self._layer_names
        }

    def bind_cache(
        self,
        storage: KVCacheStorage,
        *,
        dtype: mx.Dtype,
        block_size: int,
    ) -> int:
        if self._qsa_indexer is None:
            return super().bind_cache(storage, dtype=dtype, block_size=block_size)
        kv_cache = MetalPagedKVCache.from_upstream(
            storage, self._layer_names, dtype=dtype
        )
        index_cache = QSAIndexerCache.from_upstream(storage, self._layer_names)
        for i, layer in enumerate(self._drafter.layers):
            layer.self_attn = QSAPagedAttentionWrapper(
                layer.self_attn,
                i,
                kv_cache,
                index_cache,
                self._qsa_indexer,
                num_qsa_layers=len(self._drafter.layers),
            )
        return storage.specs[self._layer_names[0]].block_size

    def _fuse_inputs(self, ids: mx.array, hidden: mx.array) -> mx.array:
        # mlx-vlm's head works on [batch, tokens, width]; the proposer hands
        # over rows, [tokens, width].
        drafter = self._drafter
        scale = getattr(drafter, "_input_embed_scale", 1.0)
        if hidden.ndim == 2:
            hidden = hidden[None]
        return drafter.fuse_inputs(drafter._input_embed(ids) * scale, hidden)

    def forward_step(self, tokens: mx.array, hidden: mx.array) -> mx.array:
        # The patched attention applies causal masking in the Metal kernel.
        h = self._fuse_inputs(tokens, hidden)
        ids = tokens[None] if tokens.ndim == 1 else tokens
        for layer, layer_cache in zip(
            self._drafter.layers, self._offset_caches, strict=True
        ):
            h = layer(h, ids, mask=None, cache=layer_cache, position_ids=None)
        return h[0] if h.ndim == 3 else h

    def sample_greedy(self, logits_hidden: mx.array) -> mx.array:
        mixed = self._drafter.hyper_connection_mixer(logits_hidden)
        return mx.argmax(self._drafter._lm_head_fn(mixed), axis=-1).astype(mx.int32)

    def profile_warmup(self, tokens: mx.array, max_num_seqs: int) -> None:
        # Warm the head's own kernels: fusion, the mixer and the output
        # projection. The layer's paged QSA attention runs only inside a step
        # with the target's context, whose kernels the target's warm-up covers.
        embed = self._drafter._input_embed(tokens)
        hidden = mx.zeros((1, embed.shape[1], self._streams_width), dtype=embed.dtype)
        mx.eval(self._fuse_inputs(tokens, hidden))
        rows = mx.zeros((max_num_seqs, self._streams_width), dtype=embed.dtype)
        mx.eval(self.sample_greedy(rows))


def _validate_target_dims(drafter: Any, runner: MetalModelRunner) -> None:
    # MLX-LM targets can lack the config that MLX-VLM checks.
    text = drafter.config.text_config
    for field in ("hidden_size", "vocab_size"):
        target = runner.model_args.get(field)
        if target is not None and int(getattr(text, field)) != int(target):
            raise ValueError(
                f"Qwen3.5 MTP drafter {field} does not match the target model: "
                f"drafter={getattr(text, field)}, target={target}."
            )


def build_qwen_mtp_proposer(runner: MetalModelRunner) -> TargetDependentARProposer:
    from mlx_vlm.speculative.drafters import (
        load_drafter,
        validate_drafter_compatibility,
    )

    from vllm_metal.config import get_config

    config = runner.vllm_config
    spec = config.speculative_config
    assert spec is not None and spec.draft_model_config is not None
    if get_config().turboquant:
        raise NotImplementedError("Qwen MTP on Metal does not support TurboQuant")

    draft = spec.draft_model_config
    path = HubCache.from_config(config, draft=True).snapshot(
        get_model_download_path(draft.model, revision=draft.revision),
        revision=draft.revision,
        allow_patterns=["*.json", "*.safetensors"],
    )
    drafter, kind = load_drafter(str(path), kind="mtp")
    validate_drafter_compatibility(runner.model, drafter, kind)
    _validate_target_dims(drafter, runner)
    drafter.bind(runner.model)
    CompiledMLPBlocks.install(drafter)
    # Both projection-batching changes are present on this branch only.
    from vllm_metal.attention.runtime.hybrid import batch_row_invariant_projections
    from vllm_metal.attention.runtime.qwen4_hyper import fuse_hyper_connections

    fuse_hyper_connections(drafter)
    batch_row_invariant_projections(drafter)
    model_type = getattr(draft.hf_config, "model_type", None)
    policy = getattr(runner, "_cache_policy", None)
    qsa_indexer = policy.paged_qsa_indexer if policy is not None else None
    if model_type == "qwen4_exp_mtp":
        # The head reads the target's hyper-connection state before the final
        # mixer; the model adapter hands that state to the drafter.
        runner._model_adapter.capture_pre_mixer_hidden = True
        adapter: QwenMTPAdapter = Qwen4MTPAdapter(drafter, qsa_indexer)
    else:
        adapter = QwenMTPAdapter(drafter)
    logger.info(
        "Qwen MTP drafter loaded from %s (%d layer(s))",
        draft.model,
        len(drafter.layers),
    )
    return TargetDependentARProposer(adapter=adapter, runner=runner)
