# SPDX-License-Identifier: Apache-2.0
"""Layer outputs are submitted for evaluation as soon as they are built."""

import mlx.core as mx
import mlx.nn as nn
import pytest

import vllm_metal.attention.runtime.hybrid as hybrid_runtime
from vllm_metal import envs
from vllm_metal.attention.runtime.hybrid import install_async_layer_eval


class _Text(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = nn.Module()
        self.model.layers = [_Layer(), _Layer()]  # type: ignore[attr-defined]
        self.lm_head = nn.Linear(4, 4)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def __call__(self, x: mx.array) -> tuple[mx.array, mx.array]:
        y = self.linear(x)
        return y, x + y


@pytest.fixture
def _force_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VLLM_METAL_ASYNC_LAYER_EVAL", "1")


def test_outputs_are_submitted_as_built(
    monkeypatch: pytest.MonkeyPatch, _force_on: None
) -> None:
    submitted: list = []
    monkeypatch.setattr(mx, "async_eval", lambda *arrays: submitted.extend(arrays))
    model = _Text()
    assert install_async_layer_eval(model) == 2
    x = mx.ones((1, 1, 4))
    out = model.model.layers[0](x)
    assert len(submitted) == 2
    mx.eval(out)
    assert mx.array_equal(out[1], x + out[0])


def test_second_call_changes_nothing(
    monkeypatch: pytest.MonkeyPatch, _force_on: None
) -> None:
    model = _Text()
    assert install_async_layer_eval(model) == 2
    assert install_async_layer_eval(model) == 0


def test_toggle_off_and_small_models(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _Text()
    monkeypatch.setenv("VLLM_METAL_ASYNC_LAYER_EVAL", "auto")
    assert envs.VLLM_METAL_ASYNC_LAYER_EVAL == "auto"
    assert install_async_layer_eval(model) == 0
    monkeypatch.setenv("VLLM_METAL_ASYNC_LAYER_EVAL", "0")
    assert install_async_layer_eval(model) == 0
    monkeypatch.setenv("VLLM_METAL_ASYNC_LAYER_EVAL", "1")
    assert install_async_layer_eval(model) == 2


def test_auto_uses_the_flat_parameter_count(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VLLM_METAL_ASYNC_LAYER_EVAL", "auto")
    model = _Text()  # nested modules and a list: parameters() is a tree
    count = hybrid_runtime._parameter_count(
        model.parameters()
    )  # nested modules and a list
    # three small layers (two decoder layers, the head), each a 4x4 weight
    # and a bias of 4: the list of layers must be walked like the dicts.
    assert count == 3 * (4 * 4 + 4)
    monkeypatch.setattr(hybrid_runtime, "_ASYNC_LAYER_EVAL_MIN_PARAMS", count)
    assert hybrid_runtime._async_layer_eval_enabled(model)
    monkeypatch.setattr(hybrid_runtime, "_ASYNC_LAYER_EVAL_MIN_PARAMS", count + 1)
    assert not hybrid_runtime._async_layer_eval_enabled(model)
