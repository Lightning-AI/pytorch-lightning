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
import re
from copy import deepcopy
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from lightning.fabric import Fabric
from lightning.fabric.plugins.precision.amp import MixedPrecision


def test_amp_precision_default_scaler():
    precision = MixedPrecision(precision="16-mixed", device=Mock())
    assert isinstance(precision.scaler, torch.amp.GradScaler)


def test_amp_precision_scaler_with_bf16():
    with pytest.raises(ValueError, match="`precision='bf16-mixed'` does not use a scaler"):
        MixedPrecision(precision="bf16-mixed", device=Mock(), scaler=Mock())

    precision = MixedPrecision(precision="bf16-mixed", device=Mock())
    assert precision.scaler is None


def test_amp_precision_forward_context():
    """Test to ensure that the context manager correctly is set to bfloat16 on CPU and CUDA."""
    precision = MixedPrecision(precision="16-mixed", device="cuda")
    assert precision.device == "cuda"
    assert isinstance(precision.scaler, torch.amp.GradScaler)
    assert torch.get_default_dtype() == torch.float32
    with precision.forward_context():
        assert torch.get_autocast_gpu_dtype() == torch.float16

    precision = MixedPrecision(precision="bf16-mixed", device="cpu")
    assert precision.device == "cpu"
    assert precision.scaler is None
    with precision.forward_context():
        assert torch.get_autocast_cpu_dtype() == torch.bfloat16

    context_manager = precision.forward_context()
    assert isinstance(context_manager, torch.autocast)
    assert context_manager.fast_dtype == torch.bfloat16


def test_amp_precision_backward():
    precision = MixedPrecision(precision="16-mixed", device="cuda")
    precision.scaler = Mock()
    precision.scaler.scale = Mock(side_effect=(lambda x: x))
    tensor = Mock()
    model = Mock()
    precision.backward(tensor, model, "positional-arg", keyword="arg")
    precision.scaler.scale.assert_called_once_with(tensor)
    tensor.backward.assert_called_once_with("positional-arg", keyword="arg")


def test_amp_precision_optimizer_step_with_scaler():
    precision = MixedPrecision(precision="16-mixed", device="cuda")
    precision.scaler = Mock()
    optimizer = Mock()

    precision.optimizer_step(optimizer, keyword="arg")
    precision.scaler.step.assert_called_once_with(optimizer, keyword="arg")
    precision.scaler.update.assert_called_once()


def test_amp_precision_optimizer_step_without_scaler():
    precision = MixedPrecision(precision="bf16-mixed", device="cuda")
    assert precision.scaler is None
    optimizer = Mock()

    precision.optimizer_step(optimizer, keyword="arg")
    optimizer.step.assert_called_once_with(keyword="arg")


def test_amp_precision_parameter_validation():
    MixedPrecision("16-mixed", "cpu")  # should not raise exception
    MixedPrecision("bf16-mixed", "cpu")

    with pytest.raises(
        ValueError,
        match=re.escape("Passed `MixedPrecision(precision='16')`. Precision must be '16-mixed' or 'bf16-mixed'"),
    ):
        MixedPrecision("16", "cpu")

    with pytest.raises(
        ValueError,
        match=re.escape("Passed `MixedPrecision(precision=16)`. Precision must be '16-mixed' or 'bf16-mixed'"),
    ):
        MixedPrecision(16, "cpu")

    with pytest.raises(
        ValueError,
        match=re.escape("Passed `MixedPrecision(precision='bf16')`. Precision must be '16-mixed' or 'bf16-mixed'"),
    ):
        MixedPrecision("bf16", "cpu")


@pytest.mark.parametrize(
    ("precision", "dtype", "offset"),
    [("bf16-mixed", torch.bfloat16, 1000.0), ("16-mixed", torch.float16, 70000.0)],
)
def test_amp_preserves_inputs_for_sensitive_operations(precision, dtype, offset):
    model = torch.nn.Sequential(torch.nn.LayerNorm(4), torch.nn.Linear(4, 2))
    reference = deepcopy(model)
    reference_optimizer = torch.optim.SGD(reference.parameters(), lr=0.1)
    inputs = (torch.arange(4, dtype=torch.float32) + offset).unsqueeze(0).requires_grad_()
    reference_inputs = inputs.detach().clone().requires_grad_()

    with torch.autocast("cpu", dtype=dtype):
        expected = reference(reference_inputs)
    expected.float().square().sum().backward()
    reference_optimizer.step()

    # A unit scale keeps the native-autocast reference and Fabric optimizer steps directly comparable.
    scaler = torch.amp.GradScaler("cpu", init_scale=1.0) if precision == "16-mixed" else None
    plugin = MixedPrecision(precision, device="cpu", scaler=scaler)
    fabric = Fabric(accelerator="cpu", devices=1, plugins=plugin)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    wrapped, optimizer = fabric.setup(model, optimizer)
    linear_dtypes = []
    handle = model[1].register_forward_hook(lambda module, args, output: linear_dtypes.append(output.dtype))
    actual = wrapped(inputs)
    handle.remove()

    # LayerNorm needs the original FP32 values; the following Linear still runs at the AMP dtype.
    assert linear_dtypes == [dtype]
    torch.testing.assert_close(actual, expected.float())
    fabric.backward(actual.square().sum())
    optimizer.step()
    torch.testing.assert_close(inputs.grad, reference_inputs.grad)
    for parameter, expected_parameter in zip(model.parameters(), reference.parameters()):
        torch.testing.assert_close(parameter.grad, expected_parameter.grad)
        torch.testing.assert_close(parameter, expected_parameter)


def test_amp_converts_numpy_float64_for_linear():
    fabric = Fabric(accelerator="cpu", devices=1, precision="bf16-mixed")
    model = torch.nn.Linear(4, 2)
    inputs = torch.from_numpy(np.arange(8, dtype=np.float64).reshape(2, 4))
    with torch.autocast("cpu", dtype=torch.bfloat16):
        expected = model(inputs.to(torch.get_default_dtype()))

    dtypes = []
    handle = model.register_forward_hook(lambda module, args, output: dtypes.append((args[0].dtype, output.dtype)))
    actual = fabric.setup(model)(inputs)
    handle.remove()

    assert inputs.dtype == torch.float64
    assert dtypes == [(torch.get_default_dtype(), torch.bfloat16)]
    assert actual.dtype == torch.get_default_dtype()
    torch.testing.assert_close(actual, expected.to(torch.get_default_dtype()))
