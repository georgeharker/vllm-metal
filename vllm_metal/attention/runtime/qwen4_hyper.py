# SPDX-License-Identifier: Apache-2.0
"""Fewer-dispatch Qwen4 hyper-connection blocks.

Qwen4 decode is bound by kernel count: each of its 81 hyper-connection blocks
runs an RMSNorm and three small quantized projections on the same normalized
input. ``FusedHyperConnection`` wraps an mlx-vlm ``Qwen4ExpGatedResidual``
per instance and runs ``input_mix_weight_down`` and ``block_inject_weight``
as one quantized matmul over a stacked table (the originals become row views
of it, so nothing is duplicated). It reuses mlx-vlm's pointwise functions:
single-row steps match mlx-vlm's block bit for bit, and multi-row decode
steps match it once its projections run batched (see
``batch_row_invariant_projections``).
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from vllm_metal import envs


def _quantized(module: Any) -> Any:
    # G wraps block_inject_weight; reach the quantized projection inside.
    return getattr(module, "inner", module)


def _stack_projections(mods: list[Any]) -> tuple | None:
    """Stack same-format quantized projections row-wise; rebind them as views."""
    if not all(isinstance(m, nn.QuantizedLinear) for m in mods):
        return None
    formats = {(m.bits, m.group_size, getattr(m, "mode", "affine")) for m in mods}
    if len(formats) != 1 or any("bias" in m for m in mods):
        return None
    if len({m.biases is None for m in mods}) != 1:
        return None
    weight = mx.concatenate([m.weight for m in mods], axis=0)
    scales = mx.concatenate([m.scales for m in mods], axis=0)
    biases = None
    if mods[0].biases is not None:
        biases = mx.concatenate([m.biases for m in mods], axis=0)
    mx.eval(weight, scales, *([] if biases is None else [biases]))
    start = 0
    for m in mods:
        rows = slice(start, start + m.weight.shape[0])
        m.weight, m.scales = weight[rows], scales[rows]
        if biases is not None:
            m.biases = biases[rows]
        mx.eval(m.weight, m.scales, *([] if biases is None else [m.biases]))
        start += m.weight.shape[0]
    return weight, scales, biases, formats.pop()


class FusedHyperConnection(nn.Module):
    """An mlx-vlm Qwen4 hyper-connection block with its two input projections merged."""

    def __init__(self, inner: Any) -> None:
        super().__init__()
        import mlx_vlm.models.qwen4_exp.language as q4

        self.inner = inner
        hc, d = inner.hc_count, inner.hidden_size
        state = {
            "pointwise": q4._qwen4_hyper_pointwise(hc, d),
            "lowrank": inner.input_mix_weight_down.weight.shape[0],
            "stacked": None,
        }
        if "block_inject_weight" in inner:
            state["stacked"] = _stack_projections(
                [inner.input_mix_weight_down, _quantized(inner.block_inject_weight)]
            )
        # Plain attribute, not a parameter: the table aliases the originals.
        object.__setattr__(self, "_state", state)

    def __call__(self, hyper_input: mx.array):
        inner, state = self.inner, self._state
        activate, mix_streams, injection_gate = state["pointwise"]
        stacked = state["stacked"]
        if stacked is None:
            return inner(hyper_input)
        normed = inner.hc_norm(hyper_input)
        weight, scales, biases, (bits, group_size, mode) = stacked
        projected = mx.quantized_matmul(
            normed,
            weight,
            scales,
            biases,
            transpose=True,
            group_size=group_size,
            bits=bits,
            mode=mode,
        )
        lowrank = state["lowrank"]
        mix = activate(projected[..., :lowrank])
        injection_weights = injection_gate(projected[..., lowrank:])
        mixed_input = mix_streams(inner.input_mix_weight_up(mix), normed)
        return mixed_input, hyper_input, injection_weights


def fuse_hyper_connections(model: nn.Module) -> int:
    """Wrap every mlx-vlm Qwen4 hyper-connection block in ``model``; return how many."""
    if not envs.VLLM_METAL_QWEN4_FUSED_HYPER_CONNECTIONS or not isinstance(
        model, nn.Module
    ):
        return 0
    try:
        import mlx_vlm.models.qwen4_exp.language as q4
    except ImportError:
        return 0
    targets = [
        (module, name)
        for _, module in model.named_modules()
        if not isinstance(module, FusedHyperConnection)
        for name, child in list(module.items())
        if type(child) is q4.Qwen4ExpGatedResidual
    ]
    for module, name in targets:
        module[name] = FusedHyperConnection(module[name])
    return len(targets)
