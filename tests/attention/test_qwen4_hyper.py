# SPDX-License-Identifier: Apache-2.0
"""Fused Qwen4 hyper-connection blocks match mlx-vlm's."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

q4 = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from vllm_metal.attention.runtime.hybrid import (  # noqa: E402
    batch_row_invariant_projections,
)
from vllm_metal.attention.runtime.qwen4_hyper import (  # noqa: E402
    FusedHyperConnection,
    fuse_hyper_connections,
    group_rms_norm,
)

_CFG = SimpleNamespace(hc_count=4, hidden_size=128, rms_norm_eps=1e-6, hc_lowrank=64)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.attn_hyper_connection = q4.Qwen4ExpGatedResidual(_CFG)
        self.mlp_hyper_connection = q4.Qwen4ExpGatedResidual(_CFG)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = [_Layer(), _Layer()]
        self.hyper_connection_mixer = q4.Qwen4ExpGatedResidual(_CFG, use_combine=False)


def _model() -> nn.Module:
    model = _Model()
    for _, m in model.named_modules():
        if isinstance(m, q4.Qwen4ExpRMSNorm):
            m.weight = 0.1 * mx.random.normal(m.weight.shape, key=mx.random.key(1))
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def _inputs(rows: int) -> mx.array:
    d = _CFG.hc_count * _CFG.hidden_size
    return mx.random.normal((1, rows, d), key=mx.random.key(rows)).astype(mx.bfloat16)


def _run(block: nn.Module, x: mx.array) -> tuple[mx.array, ...]:
    out = block(x)
    mx.eval(out)
    return out if isinstance(out, tuple) else (out,)


def test_wraps_every_block_once() -> None:
    model = _model()
    assert fuse_hyper_connections(model) == 5
    assert isinstance(model.layers[0].attn_hyper_connection, FusedHyperConnection)
    assert isinstance(model.hyper_connection_mixer, FusedHyperConnection)
    assert fuse_hyper_connections(model) == 0


def test_single_row_matches_mlx_vlm_exactly() -> None:
    model = _model()
    x = _inputs(1)
    blocks = [model.layers[0].attn_hyper_connection, model.hyper_connection_mixer]
    ref = [_run(b, x) for b in blocks]
    fuse_hyper_connections(model)
    fused = [model.layers[0].attn_hyper_connection, model.hyper_connection_mixer]
    for r, b in zip(ref, fused, strict=True):
        for a, c in zip(r, _run(b, x), strict=True):
            assert mx.array_equal(a, c)


def test_prefill_rows_match_within_bf16_rounding() -> None:
    model = _model()
    x = _inputs(512)
    block = model.layers[1].mlp_hyper_connection
    ref = _run(block, x)
    fuse_hyper_connections(model)
    for a, c in zip(ref, _run(model.layers[1].mlp_hyper_connection, x), strict=True):
        a32, c32 = a.astype(mx.float32), c.astype(mx.float32)
        assert float(mx.abs(a32 - c32).max()) <= 4 * 2.0**-8 * float(mx.abs(a32).max())


@pytest.mark.parametrize("rows", [2, 4, 8])
def test_decode_rows_match_batched_mlx_vlm_exactly(rows: int) -> None:
    # In serving the row-invariant projections already run batched (G).
    model = _model()
    batch_row_invariant_projections(model)
    x = _inputs(rows)
    ref = _run(model.layers[0].attn_hyper_connection, x)
    fuse_hyper_connections(model)
    for a, c in zip(ref, _run(model.layers[0].attn_hyper_connection, x), strict=True):
        assert mx.array_equal(a, c)


def test_env_switch_leaves_blocks_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_METAL_QWEN4_FUSED_HYPER_CONNECTIONS", "0")
    model = _model()
    assert fuse_hyper_connections(model) == 0
    assert type(model.layers[0].attn_hyper_connection) is q4.Qwen4ExpGatedResidual


# One rounding step of each output dtype (two for fp32, whose output exposes
# the summation order and rsqrt rounding directly).
_STEP = {mx.bfloat16: 2.0**-7, mx.float16: 2.0**-10, mx.float32: 2.0**-21}


@pytest.mark.parametrize("dtype", [mx.bfloat16, mx.float16, mx.float32])
@pytest.mark.parametrize("rows", [1, 7, 64])
def test_group_rms_norm_matches_mlx_vlm_to_one_rounding_step(
    dtype: mx.Dtype, rows: int
) -> None:
    # Same fp32 formula; only the summation order differs, which flips the
    # final rounding of a few elements by one step.
    hc, d = 4, 2048
    norm = q4.Qwen4ExpRMSNorm(hc * d, group_size=d, eps=1e-6)
    norm.weight = 0.1 * mx.random.normal((hc * d,), key=mx.random.key(7))
    x = (3 * mx.random.normal((1, rows, hc * d), key=mx.random.key(rows))).astype(dtype)
    ref, out = norm(x), group_rms_norm(x, norm.weight, hc, d, norm.eps)
    mx.eval(ref, out)
    r32, o32 = ref.astype(mx.float32), out.astype(mx.float32)
    step = _STEP[dtype] * mx.maximum(mx.abs(r32), mx.abs(o32))
    assert bool(mx.all(mx.abs(r32 - o32) <= step))
    if dtype != mx.float32:
        assert float((ref != out).sum()) / ref.size < 1e-3
