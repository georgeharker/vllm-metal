# SPDX-License-Identifier: Apache-2.0
"""Fewer-dispatch Qwen4 hyper-connection blocks.

Qwen4 decode is bound by kernel count: each of its 81 hyper-connection blocks
runs a grouped RMSNorm and three small quantized projections. The norm runs
as one Metal kernel computing mlx-vlm's formula in fp32.
``FusedHyperConnection`` wraps an mlx-vlm ``Qwen4ExpGatedResidual`` per
instance and runs ``input_mix_weight_down`` and ``block_inject_weight`` as one
quantized matmul over a stacked table (the originals become row views of it,
so nothing is duplicated). The block's pointwise formulas are kept here rather
than imported from mlx-vlm; ``tests/attention/test_qwen4_hyper.py`` checks the
result against mlx-vlm's own block bit for bit at decode sizes.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from vllm_metal import envs

# One threadgroup per (row, stream): fp32 sum of squares, then
# x * rsqrt(mean + eps) * (1 + w[stream]), as mlx-vlm's grouped Qwen4 RMSNorm.
_GROUP_RMS_NORM_SOURCE = """
    uint g = threadgroup_position_in_grid.y;
    uint t = thread_position_in_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    threadgroup float partial[32];
    const uint base = g * D;
    float acc = 0.0f;
    for (uint i = t; i < D; i += TG) {
        float v = float(x[base + i]);
        acc += v * v;
    }
    acc = simd_sum(acc);
    if (lane == 0) partial[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float v = lane < (TG / 32) ? partial[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0) partial[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float r = metal::precise::rsqrt(partial[0] / float(D) + EPS);
    const uint wbase = (g % HC) * D;
    for (uint i = t; i < D; i += TG) {
        out[base + i] = static_cast<T>(float(x[base + i]) * r * (1.0f + float(w[wbase + i])));
    }
"""
_THREADS = 256
_norm_kernels: dict[float, Any] = {}


def group_rms_norm(
    x: mx.array, weight: mx.array, hc: int, d: int, eps: float
) -> mx.array:
    """mlx-vlm's grouped Qwen4 RMSNorm (``hc`` streams of ``d``) as one kernel."""
    kernel: Any = _norm_kernels.get(eps)
    if kernel is None:
        kernel = mx.fast.metal_kernel(
            name="qwen4_hc_group_rms_norm",
            input_names=["x", "w"],
            output_names=["out"],
            source=_GROUP_RMS_NORM_SOURCE.replace("EPS", repr(float(eps)) + "f"),
        )
        _norm_kernels[eps] = kernel
    return kernel(
        inputs=[x, weight],
        template=[("T", x.dtype), ("D", d), ("HC", hc), ("TG", _THREADS)],
        grid=(_THREADS, x.size // d, 1),
        threadgroup=(_THREADS, 1, 1),
        output_shapes=[x.shape],
        output_dtypes=[x.dtype],
    )[0]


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


def _pointwise(hc: int, d: int) -> tuple[Any, Any, Any]:
    """The block's pointwise functions, as mlx-vlm defines them.

    Kept here rather than imported from mlx-vlm so the wrapper depends only on
    the checkpoint's attribute names; ``tests/attention/test_qwen4_hyper.py``
    checks the result against mlx-vlm's own block bit for bit.
    """

    def activate(projected: mx.array) -> mx.array:
        return nn.silu(projected / hc)

    def mix_streams(projected: mx.array, normed: mx.array) -> mx.array:
        mix = mx.sigmoid(projected).reshape(*projected.shape[:-1], hc, d)
        streams = normed.reshape(*normed.shape[:-1], hc, d)
        return mx.mean(mix * streams, axis=-2)

    def injection_gate(projected: mx.array) -> mx.array:
        return 2 * mx.sigmoid(projected / hc)

    return activate, mix_streams, injection_gate


class FusedHyperConnection(nn.Module):
    """An mlx-vlm Qwen4 hyper-connection block with its two input projections merged."""

    def __init__(self, inner: Any) -> None:
        super().__init__()

        self.inner = inner
        hc, d = inner.hc_count, inner.hidden_size
        state = {
            "pointwise": _pointwise(hc, d),
            "lowrank": inner.input_mix_weight_down.weight.shape[0],
            "stacked": None,
        }
        if "block_inject_weight" in inner:
            state["stacked"] = _stack_projections(
                [inner.input_mix_weight_down, _quantized(inner.block_inject_weight)]
            )
        # Plain attribute, not a parameter: the table aliases the originals.
        object.__setattr__(self, "_state", state)

    def __call__(
        self, hyper_input: mx.array
    ) -> mx.array | tuple[mx.array, mx.array, mx.array]:
        inner, state = self.inner, self._state
        activate, mix_streams, injection_gate = state["pointwise"]
        stacked = state["stacked"]
        if stacked is None:
            return inner(hyper_input)
        norm = inner.hc_norm
        normed = group_rms_norm(
            hyper_input, norm.weight, inner.hc_count, inner.hidden_size, norm.eps
        )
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
