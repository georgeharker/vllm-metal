# SPDX-License-Identifier: Apache-2.0
"""Qwen4's row-invariant projections run batched once wrapped."""

import mlx.core as mx
import mlx.nn as nn
import pytest

from vllm_metal.attention.runtime.hybrid import (
    BatchedProjection,
    batch_row_invariant_projections,
)

language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")


class _Block(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.shared_expert_gate = nn.Linear(256, 1, bias=False)
        self.block_inject_weight = nn.Linear(256, 8, bias=False)
        self.other = nn.Linear(256, 8, bias=False)


def _quantized_model() -> nn.Module:
    model = nn.Sequential(_Block(), _Block())
    nn.quantize(model, group_size=64, bits=4)
    mx.eval(model.parameters())
    return model


def test_wraps_only_the_row_invariant_projections() -> None:
    model = _quantized_model()
    assert batch_row_invariant_projections(model) == 4
    for block in model.layers:
        assert isinstance(block.shared_expert_gate, BatchedProjection)
        assert isinstance(block.block_inject_weight, BatchedProjection)
        assert isinstance(block.other, nn.QuantizedLinear)
    # Idempotent: wrapped projections are no longer quantized linears.
    assert batch_row_invariant_projections(model) == 0


def test_mlx_vlm_runs_wrapped_projections_batched() -> None:
    model = _quantized_model()
    block = model.layers[0]
    proj = block.block_inject_weight
    x = mx.random.normal((1, 5, 256), key=mx.random.key(0)).astype(mx.bfloat16)
    batched = proj(x)
    batch_row_invariant_projections(model)
    wrapped = language._row_invariant_quantized_projection(block.block_inject_weight, x)
    mx.eval(batched, wrapped)
    assert mx.array_equal(wrapped, batched)
    # Unwrapped projections keep mlx-vlm's singleton path.
    assert language.singleton_quantized_linear(block.other, x) is not None
    assert language.singleton_quantized_linear(block.block_inject_weight, x) is None


def test_env_switch_keeps_mlx_vlm_per_row_path(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_METAL_QWEN4_BATCHED_PROJECTIONS", "0")
    model = _quantized_model()
    assert batch_row_invariant_projections(model) == 0
    assert isinstance(model.layers[0].shared_expert_gate, nn.QuantizedLinear)
