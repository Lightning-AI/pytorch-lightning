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
import os
from unittest import mock

import pytest
import torch
import torch.nn as nn

from lightning.fabric import Fabric
from lightning.fabric.plugins import HalfPrecision, MixedPrecision
from tests_fabric.helpers.runif import RunIf


class _HalfPrecisionModule(nn.Module):
    def __init__(self, expected_dtype: torch.dtype) -> None:
        super().__init__()
        self.expected_dtype = expected_dtype
        self.layer = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == self.expected_dtype
        assert torch.tensor([0.0]).dtype == self.expected_dtype
        output = self.layer(x)
        assert output.dtype == self.expected_dtype
        return output


class _MixedPrecisionModule(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layer = nn.Linear(32, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        assert x.dtype == torch.bfloat16
        assert torch.is_autocast_enabled("tpu")
        output = self.layer(x)
        assert output.dtype == torch.bfloat16
        return output


def _run_half_precision(fabric: Fabric, expected_dtype: torch.dtype) -> None:
    with fabric.init_module():
        model = _HalfPrecisionModule(expected_dtype)

    assert model.layer.weight.dtype == model.layer.bias.dtype == expected_dtype
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    model, optimizer = fabric.setup(model, optimizer)

    batch = torch.rand(2, 32, device=fabric.device)
    assert batch.dtype == torch.float32

    output = model(batch)
    assert output.dtype == torch.float32

    loss = torch.nn.functional.mse_loss(output, torch.ones_like(output))
    fabric.backward(loss)
    assert model.layer.weight.grad is not None
    assert model.layer.weight.grad.dtype == expected_dtype

    optimizer.step()
    optimizer.zero_grad()


def _run_bf16_mixed_precision(fabric: Fabric) -> None:
    model = _MixedPrecisionModule()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
    model, optimizer = fabric.setup(model, optimizer)

    assert model.layer.weight.dtype == torch.float32
    batch = torch.rand(2, 32, device=fabric.device)
    assert batch.dtype == torch.float32

    output = model(batch)
    assert output.dtype == torch.float32

    loss = torch.nn.functional.mse_loss(output, torch.ones_like(output))
    fabric.backward(loss)
    assert model.layer.weight.grad is not None
    assert model.layer.weight.grad.dtype == torch.float32

    optimizer.step()
    optimizer.zero_grad()


@pytest.mark.parametrize(("precision", "expected_dtype"), [("16-true", torch.float16), ("bf16-true", torch.bfloat16)])
@RunIf(tpu=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_torch_tpu_half_precision(precision, expected_dtype):
    fabric = Fabric(accelerator="tpu", devices=1, precision=precision)
    assert isinstance(fabric._precision, HalfPrecision)
    fabric.launch(_run_half_precision, expected_dtype=expected_dtype)


@RunIf(tpu=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_torch_tpu_bf16_mixed_precision():
    fabric = Fabric(accelerator="tpu", devices=1, precision="bf16-mixed")
    assert isinstance(fabric._precision, MixedPrecision)
    assert fabric._precision.device == "tpu"
    fabric.launch(_run_bf16_mixed_precision)
