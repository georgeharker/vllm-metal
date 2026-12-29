# SPDX-License-Identifier: Apache-2.0
"""Stacked GDN input projections equal the four separate quantized calls."""

from __future__ import annotations

import mlx.core as mx
import mlx.nn as nn
import pytest

from vllm_metal.attention.impls.linear import merge_gdn_input_projections


class _GDNInputs(nn.Module):
    def __init__(
        self, hidden: int = 128, conv: int = 192, z: int = 128, heads: int = 4
    ) -> None:
        super().__init__()
        self.in_proj_qkv = nn.Linear(hidden, conv, bias=False)
        self.in_proj_z = nn.Linear(hidden, z, bias=False)
        self.in_proj_b = nn.Linear(hidden, heads, bias=False)
        self.in_proj_a = nn.Linear(hidden, heads, bias=False)


def _quantized(bits_b: int = 8) -> nn.Module:
    mx.random.seed(0)
    m = _GDNInputs()
    nn.quantize(m, group_size=64, bits=8)
    if bits_b != 8:
        m.in_proj_b = nn.QuantizedLinear.from_linear(
            nn.Linear(128, 4, bias=False), group_size=64, bits=bits_b
        )
    mx.eval(m.parameters())
    return m


_NAMES = ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")


def _separate_and_stacked(
    rows: int,
) -> tuple[nn.Module, mx.array, list[mx.array], list[mx.array]]:
    m = _quantized()
    x = mx.random.normal((1, rows, 128)).astype(mx.bfloat16)
    ref = [getattr(m, n)(x) for n in _NAMES]
    mx.eval(ref)
    merged = merge_gdn_input_projections(m)
    assert merged is not None
    weight, scales, biases, (bits, gs, mode), splits = merged
    out = mx.split(
        mx.quantized_matmul(
            x,
            weight,
            scales,
            biases,
            transpose=True,
            group_size=gs,
            bits=bits,
            mode=mode,
        ),
        list(splits),
        axis=-1,
    )
    return m, x, ref, out


@pytest.mark.parametrize("rows", [1, 5])
def test_stacked_projection_is_exact_for_decode_rows_and_rebinds_views(
    rows: int,
) -> None:
    m, x, ref, out = _separate_and_stacked(rows)
    for a, b in zip(ref, out, strict=True):
        assert mx.array_equal(a, b)
    # The original modules still compute the same thing from the views.
    for name, a in zip(_NAMES, ref, strict=True):
        assert mx.array_equal(getattr(m, name)(x), a)


@pytest.mark.parametrize("rows", [64, 512])
def test_stacked_projection_matches_prefill_rows_within_bf16_rounding(
    rows: int,
) -> None:
    # Tiled prefill kernels may accumulate the wider table in a different
    # order, so allow a few bf16 ulps of each output's magnitude.
    _, _, ref, out = _separate_and_stacked(rows)
    for a, b in zip(ref, out, strict=True):
        a32, b32 = a.astype(mx.float32), b.astype(mx.float32)
        bound = 4 * 2.0**-8 * float(mx.abs(a32).max())
        assert float(mx.abs(a32 - b32).max()) <= bound


def test_mixed_formats_and_env_switch_are_left_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert merge_gdn_input_projections(_quantized(bits_b=4)) is None
    unquantized = _GDNInputs()
    assert merge_gdn_input_projections(unquantized) is None
    monkeypatch.setenv("VLLM_METAL_GDN_MERGED_PROJECTIONS", "0")
    assert merge_gdn_input_projections(_quantized()) is None
