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
from unittest.mock import ANY

import pytest
import torch

from lightning.fabric import Fabric, seed_everything
from lightning.fabric.utilities.distributed import ReduceOp
from tests_fabric.helpers.runif import RunIf


def _broadcast_on_tpu_fn(fabric: Fabric) -> None:
    obj = torch.tensor(fabric.global_rank)
    assert obj.device.type == "cpu"
    src = 0
    result = fabric.broadcast(obj, src)
    assert result.item() == src
    assert result.device.type == "cpu"

    tensor = torch.tensor(fabric.global_rank, device=fabric.device, dtype=torch.bfloat16)
    payload = ("ver_0.5", "logger_name", fabric.global_rank, tensor)
    result = fabric.broadcast(payload, src=src)
    assert result == ("ver_0.5", "logger_name", src, ANY)
    assert result[3].device.type == "tpu"
    assert result[3].dtype == torch.bfloat16
    assert result[3].item() == src


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_broadcast_on_tpu():
    """Checks if an object from the main process is broadcast to other processes correctly."""
    fabric = Fabric(accelerator="tpu", devices="auto", strategy="ddp_spawn")
    fabric.launch(_broadcast_on_tpu_fn)


def _tpu_reduce_fn(fabric: Fabric) -> None:
    with pytest.raises(RuntimeError, match="Move the tensor to fabric.device before calling all_reduce"):
        fabric.all_reduce(torch.tensor(1.0, device="cpu"))

    world_size = fabric.world_size
    for reduce_op in ("mean", "AVG", "sum", ReduceOp.SUM, ReduceOp.MAX, ReduceOp.MIN):
        tensor = torch.tensor(float(fabric.global_rank + 1), device=fabric.device)
        result = fabric.all_reduce(tensor, reduce_op=reduce_op)
        if reduce_op in ("mean", "AVG"):
            expected = (world_size + 1) / 2.0
        elif reduce_op in ("sum", ReduceOp.SUM):
            expected = world_size * (world_size + 1) / 2.0
        elif reduce_op == ReduceOp.MAX:
            expected = float(world_size)
        else:
            expected = 1.0
        torch.testing.assert_close(result.cpu(), torch.tensor(expected))

    scalar_result = fabric.all_reduce(1.0, reduce_op="sum")
    torch.testing.assert_close(scalar_result.cpu(), torch.tensor(float(world_size)))


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_tpu_reduce():
    """Test TPU all_reduce operations across processes."""
    fabric = Fabric(accelerator="tpu", devices="auto", strategy="ddp_spawn")
    fabric.launch(_tpu_reduce_fn)


def _tpu_all_gather_fn(fabric: Fabric) -> None:
    for sync_grads in (True, False):
        tensor = torch.tensor(1.0, device=fabric.device, requires_grad=True)
        result = fabric.all_gather(tensor, sync_grads=sync_grads)
        assert result.shape == (fabric.world_size,)
        assert result.device.type == "tpu"
        summed = result.sum()
        assert torch.equal(summed.cpu(), torch.tensor(float(fabric.world_size)))
        if sync_grads:
            summed.backward()
            assert tensor.grad is not None
            assert tensor.grad.shape == ()
            assert torch.equal(tensor.grad.cpu(), torch.tensor(float(fabric.world_size)))
        else:
            assert not result.requires_grad
            assert tensor.grad is None

    vec = torch.tensor([1.0, 2.0], device=fabric.device, requires_grad=True)
    vec_result = fabric.all_gather(vec, sync_grads=True)
    assert vec_result.shape == (fabric.world_size, 2)
    vec_result.sum().backward()
    assert vec.grad is not None
    assert torch.equal(vec.grad.cpu(), torch.full((2,), float(fabric.world_size)))


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_tpu_all_gather():
    """Test all_gather operation and gradient synchronization on TPU."""
    fabric = Fabric(accelerator="tpu", devices="auto", strategy="ddp_spawn")
    fabric.launch(_tpu_all_gather_fn)


def _tpu_sync_module_states_fn(fabric: Fabric) -> None:
    seed_everything(fabric.local_rank)
    model = torch.nn.Linear(1, 1).to(fabric.device)
    model = fabric.setup_module(model)
    gathered = fabric.all_gather(model.weight.detach())
    for tensor in gathered[1:]:
        assert torch.equal(gathered[0], tensor)


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_tpu_sync_module_states():
    """Test DDP model weight synchronization on TPU."""
    fabric = Fabric(accelerator="tpu", devices="auto", strategy="ddp_spawn")
    fabric.launch(_tpu_sync_module_states_fn)
