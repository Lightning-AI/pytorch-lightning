# Copyright The Lightning AI team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from unittest.mock import Mock

import pytest
import torch

from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.loops.optimization.automatic import ClosureResult
from lightning.pytorch.plugins.precision.deepspeed import DeepSpeedPrecision


def test_invalid_precision_with_deepspeed_precision():
    with pytest.raises(ValueError, match="is not supported. `precision` must be one of"):
        DeepSpeedPrecision(precision="64-true")


@pytest.mark.parametrize(
    ("precision", "expected_dtype"),
    [
        ("32-true", torch.float32),
        ("bf16-mixed", torch.bfloat16),
        ("16-mixed", torch.float16),
        ("bf16-true", torch.bfloat16),
        ("16-true", torch.float16),
    ],
)
def test_selected_dtype(precision, expected_dtype):
    plugin = DeepSpeedPrecision(precision=precision)
    assert plugin.precision == precision
    assert plugin._desired_dtype == expected_dtype


@pytest.mark.parametrize(
    ("precision", "expected_dtype"),
    [
        ("32-true", torch.float32),
        ("bf16-mixed", torch.float32),
        ("16-mixed", torch.float32),
        ("bf16-true", torch.bfloat16),
        ("16-true", torch.float16),
    ],
)
def test_module_init_context(precision, expected_dtype):
    plugin = DeepSpeedPrecision(precision=precision)
    with plugin.module_init_context():
        model = torch.nn.Linear(2, 2)
        assert torch.get_default_dtype() == expected_dtype
    assert model.weight.dtype == expected_dtype


@pytest.mark.parametrize(
    ("precision", "expected_dtype"),
    [
        ("32-true", torch.float32),
        ("bf16-mixed", torch.float32),
        ("16-mixed", torch.float32),
        ("bf16-true", torch.bfloat16),
        ("16-true", torch.float16),
    ],
)
def test_convert_module(precision, expected_dtype):
    precision = DeepSpeedPrecision(precision=precision)
    module = torch.nn.Linear(2, 2)
    assert module.weight.dtype == module.bias.dtype == torch.float32
    module = precision.convert_module(module)
    assert module.weight.dtype == module.bias.dtype == expected_dtype


def test_backward_disables_gas_scaling_in_automatic_optimization():
    engine = Mock()
    model = BoringModel()
    model.trainer = Mock(model=engine)
    loss = torch.tensor(1.0)
    plugin = DeepSpeedPrecision("32-true")

    plugin.backward(loss, model, optimizer=None)
    engine.backward.assert_called_once_with(loss, scale_wrt_gas=False)

    engine.backward.reset_mock()
    plugin.backward(loss, model, optimizer=None, scale_wrt_gas=True)
    engine.backward.assert_called_once_with(loss, scale_wrt_gas=True)


def test_backward_preserves_kwargs_in_manual_optimization():
    engine = Mock()
    model = BoringModel()
    model.automatic_optimization = False
    model.trainer = Mock(model=engine)
    loss = torch.tensor(1.0)

    DeepSpeedPrecision("32-true").backward(loss, model, optimizer=None, retain_graph=True)
    engine.backward.assert_called_once_with(loss, retain_graph=True)


def test_backward_automatic_optimization_no_double_loss_division():
    class _DummyDeepSpeedEngine:
        def __init__(self, gradient_accumulation_steps: int) -> None:
            self.gradient_accumulation_steps = gradient_accumulation_steps

        def backward(self, loss: torch.Tensor, scale_wrt_gas: bool = True) -> None:
            if scale_wrt_gas:
                loss = loss / self.gradient_accumulation_steps
            loss.backward()

    weight = torch.nn.Parameter(torch.zeros(4))
    raw_loss = (torch.tensor([4.0, 0.0, 0.0, 0.0]) * weight).sum()
    result = ClosureResult.from_training_step_output(raw_loss, normalize=2)

    model = BoringModel()
    model.trainer = Mock(model=_DummyDeepSpeedEngine(gradient_accumulation_steps=2))

    DeepSpeedPrecision("32-true").backward(result.closure_loss, model, optimizer=None)
    torch.testing.assert_close(weight.grad, torch.tensor([2.0, 0.0, 0.0, 0.0]))
