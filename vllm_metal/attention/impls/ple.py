# SPDX-License-Identifier: Apache-2.0
"""Qwen4's per-layer n-gram embedding (PLE) with per-request paged state.

A request's state is the tail of the dilated convolution input and its last
``ngram_size - 1`` token ids. A fresh request starts from a zeroed tail and
EOS context, as mlx-vlm's own cache does.
"""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import mlx.core as mx
import mlx.nn as nn
from mlx_vlm.models.cache import ArraysCache

from vllm_metal.attention import spec_verify_fixups
from vllm_metal.attention.caches.state_cache import PagedStateCache
from vllm_metal.attention.context import get_context

# mlx-vlm keeps the convolution tail and token context in these cache slots.
_CONV_TAIL_SLOT = 2
_TOKEN_CONTEXT_SLOT = 3


def is_ple_layer(module: nn.Module) -> bool:
    return hasattr(module, "ple_embedding") and hasattr(module, "short_conv_state_len")


class PLEPagedWrapper(nn.Module):
    """Run mlx-vlm's PLE layer once per packed request, or once per decode step."""

    def __init__(
        self,
        inner: nn.Module,
        layer_idx: int,
        cache_idx: int,
        state_cache: PagedStateCache,
    ) -> None:
        super().__init__()
        object.__setattr__(self, "_inner", inner)
        self.rebind_state_cache(state_cache, cache_idx=cache_idx)

    def rebind_state_cache(
        self, state_cache: PagedStateCache, *, cache_idx: int
    ) -> None:
        object.__setattr__(self, "_state_cache", state_cache)
        object.__setattr__(self, "_cache_idx", cache_idx)

    def __call__(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        cache: object | None,
        mask: mx.array | None,
    ) -> mx.array:
        ctx = get_context()
        if ctx is None:
            return self._inner(hidden_states, input_ids, cache, mask)

        state_cache = self._state_cache
        cache_idx = self._cache_idx
        boundaries = ctx.cu_seqlens
        num_requests = len(boundaries) - 1
        slots = state_cache.step_slot_ids(ctx, cache_idx, num_requests)
        ids = mx.array(slots, dtype=mx.int32)
        tails = state_cache.gather_conv_rows(cache_idx, ids).astype(hidden_states.dtype)
        contexts = state_cache.gather_recurrent_rows(cache_idx, ids).astype(mx.int64)
        fresh = mx.array([offset == 0 for offset in ctx.offsets])[:, None]
        contexts = mx.where(fresh, self._inner.ple_embedding.eos_token_id, contexts)

        verify = spec_verify_fixups.verify_request_indices(
            ctx.num_decode_requests, boundaries
        )
        verify_set = set(verify)

        if boundaries == list(range(num_requests + 1)):
            # One token per request: a single batched call.
            outputs, tails, contexts = self._forward_with_state(
                hidden_states.reshape(num_requests, 1, -1),
                input_ids.reshape(num_requests, 1),
                tails,
                contexts,
            )
            outputs = outputs.reshape(1, num_requests, -1)
        else:
            conv_inputs: dict[int, mx.array] = {}
            runs = [
                self._forward_with_state(
                    hidden_states[:, start:end],
                    input_ids[:, start:end],
                    tails[request : request + 1],
                    contexts[request : request + 1],
                    record=conv_inputs.setdefault(request, [])
                    if request in verify_set
                    else None,
                )
                for request, (start, end) in enumerate(pairwise(boundaries))
            ]
            if verify:
                self._register_verify_fixup(
                    verify,
                    boundaries,
                    slots,
                    input_ids,
                    tails,
                    contexts,
                    {r: x[0] for r, x in conv_inputs.items() if x},
                )
            outputs = mx.concatenate([run[0] for run in runs], axis=1)
            tails = mx.concatenate([run[1] for run in runs], axis=0)
            contexts = mx.concatenate([run[2] for run in runs], axis=0)

        state_cache.write_conv_rows(cache_idx, tails, ids)
        state_cache.write_recurrent_rows(cache_idx, contexts.astype(mx.float32), ids)
        return outputs

    def _register_verify_fixup(
        self,
        verify: list[int],
        boundaries: list[int],
        slots: list[int],
        input_ids: mx.array,
        tails: mx.array,
        contexts: mx.array,
        conv_inputs: dict[int, mx.array],
    ) -> None:
        """Rebuild the state of requests that rejected a draft.

        The verify forward writes each request's span-final state. A request
        that commits ``c`` of its ``n`` span rows needs the state after its
        first ``c`` rows. Both PLE states are trailing windows
        (``ArraysCache.update_window``): the conv tail of the conv-input
        history and the token context of the token-id history. So the
        committed state is the window over ``[pre-span state, first c rows]``,
        built from the pre-span state and the conv inputs the verify forward
        recorded, without re-running the layer (whose n-gram lookups miss the
        page cache under memory pressure).
        """
        state_cache, cache_idx = self._state_cache, self._cache_idx
        tail_len = self._inner.short_conv_state_len
        context_len = self._inner.ple_embedding.context_len

        def fixup(committed_rows: Sequence[int]) -> None:
            new_tails, new_contexts, new_slots = [], [], []
            for request in verify:
                start, end = boundaries[request], boundaries[request + 1]
                committed = committed_rows[request]
                if not 1 <= committed <= end - start:
                    raise ValueError(
                        "committed rows must be within the PLE verify span"
                    )
                if committed == end - start:
                    continue
                history = mx.concatenate(
                    [tails[request : request + 1], conv_inputs[request][:, :committed]],
                    axis=1,
                )
                new_tails.append(history[:, -tail_len:])
                ids = mx.concatenate(
                    [
                        contexts[request : request + 1],
                        input_ids[:, start : start + committed].astype(mx.int64),
                    ],
                    axis=-1,
                )
                new_contexts.append(ids[:, -context_len:])
                new_slots.append(slots[request])
            if not new_slots:
                return
            ids = mx.array(new_slots, dtype=mx.int32)
            state_cache.write_conv_rows(
                cache_idx, mx.concatenate(new_tails, axis=0), ids
            )
            state_cache.write_recurrent_rows(
                cache_idx,
                mx.concatenate(new_contexts, axis=0).astype(mx.float32),
                ids,
            )

        spec_verify_fixups.register(fixup)

    def _forward_with_state(
        self,
        hidden_states: mx.array,
        input_ids: mx.array,
        tails: mx.array,
        contexts: mx.array,
        record: list[mx.array] | None = None,
    ) -> tuple[mx.array, mx.array, mx.array]:
        """Run the PLE layer from explicit state; ``record`` receives its conv input."""
        cache = ArraysCache(4)
        cache[_CONV_TAIL_SLOT] = tails
        cache[_TOKEN_CONTEXT_SLOT] = contexts
        inner = self._inner
        if record is None:
            outputs = inner(hidden_states, input_ids, cache, None)
        else:
            short_conv = type(inner)._short_conv

            def recording(x: mx.array, conv_cache: Any) -> mx.array:
                record.append(x)
                return short_conv(inner, x, conv_cache)

            object.__setattr__(inner, "_short_conv", recording)
            try:
                outputs = inner(hidden_states, input_ids, cache, None)
            finally:
                object.__delattr__(inner, "_short_conv")
        return outputs, cache[_CONV_TAIL_SLOT], cache[_TOKEN_CONTEXT_SLOT]
