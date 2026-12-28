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
import sys
from unittest import mock

import pytest
import torch

from lightning.fabric import cli
from lightning.fabric.accelerators import ACCELERATOR_REGISTRY, TPUAccelerator
from lightning.fabric.accelerators.tpu import _prepare_tpu_distributed_launch
from lightning.fabric.connector import _Connector
from lightning.fabric.plugins import MixedPrecision
from lightning.fabric.strategies import DDPStrategy, SingleDeviceStrategy
from lightning.fabric.utilities.device_parser import _select_auto_accelerator
from lightning.fabric.utilities.exceptions import MisconfigurationException
from lightning.fabric.utilities.testing._runif import _runif_reasons


def test_torch_tpu_device_absence(monkeypatch):
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda check_available=False: None)
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 0)
    assert not TPUAccelerator.is_available()
    assert TPUAccelerator.auto_device_count() == 0

    def _raise_no_accelerator() -> None:
        raise RuntimeError("Cannot access accelerator device when none is available.")

    monkeypatch.setattr(torch.accelerator, "current_accelerator", _raise_no_accelerator)
    assert not TPUAccelerator.is_available()
    assert TPUAccelerator.auto_device_count() == 0

    with pytest.raises(ValueError, match="TorchTPU .* is not available"):
        cli._get_num_processes("tpu", "auto")


def test_torch_tpu_non_tpu_accelerator_ignored(monkeypatch):
    # On CPU-only hosts where torch_tpu is installed or on CUDA hosts, current_accelerator().type is not "tpu".
    fake_mod = mock.Mock(spec=["is_initialized"])
    monkeypatch.setattr(torch, "tpu", fake_mod, raising=False)
    monkeypatch.setattr(torch._C, "_get_privateuse1_backend_name", lambda: "privateuseone")
    monkeypatch.setattr(torch.accelerator, "current_accelerator", lambda check_available=False: torch.device("cuda"))
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: True)
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 4)
    assert not TPUAccelerator.is_available()
    assert TPUAccelerator.auto_device_count() == 0


def test_torch_tpu_registry_entry():
    assert ACCELERATOR_REGISTRY.available_accelerators() == {"cpu", "cuda", "mps", "tpu"}
    assert ACCELERATOR_REGISTRY["tpu"]["accelerator"] is TPUAccelerator
    assert isinstance(ACCELERATOR_REGISTRY.get("tpu"), TPUAccelerator)


def test_torch_tpu_availability_and_count(torch_tpu_available):
    assert TPUAccelerator.is_available()
    assert TPUAccelerator.auto_device_count() == 8
    assert _select_auto_accelerator() == "tpu"
    reasons, kwargs = _runif_reasons(tpu=True)
    assert reasons == []
    assert kwargs == {"tpu": True}


def test_torch_tpu_setup_device_and_teardown(monkeypatch, torch_tpu_available):
    acc = TPUAccelerator()
    device = torch.device("tpu", 0)
    acc.setup_device(device)
    torch.accelerator.set_device_index.assert_called_once_with(device)

    with pytest.raises(ValueError, match="Device should be TPU"):
        acc.setup_device(torch.device("cpu"))

    acc.teardown()
    torch.accelerator.empty_cache.assert_called_once_with()

    monkeypatch.delattr(torch.accelerator, "empty_cache", raising=False)
    acc.teardown()


@pytest.mark.parametrize(
    ("devices", "expected"),
    [
        (1, [0]),
        (4, [0, 1, 2, 3]),
        (-1, [0, 1, 2, 3, 4, 5, 6, 7]),
        ("2", [0, 1]),
        ("-1", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("0,1", [0, 1]),
        ([0], [0]),
        ([0, 1], [0, 1]),
        (0, None),
        ("0", None),
        ([], None),
    ],
)
def test_torch_tpu_parse_devices(devices, expected, torch_tpu_available):
    assert TPUAccelerator.parse_devices(devices) == expected


def test_torch_tpu_parse_devices_errors(torch_tpu_available):
    with pytest.raises(MisconfigurationException, match="only has 8 TPUs"):
        TPUAccelerator.parse_devices(9)
    with pytest.raises(MisconfigurationException, match="only has 8 TPUs"):
        TPUAccelerator.parse_devices([8])
    with pytest.raises(MisconfigurationException, match=r"Device ID's \(TPU\) must be unique"):
        TPUAccelerator.parse_devices([0, 0])
    with pytest.raises(MisconfigurationException, match="Explicit TPU device indices"):
        TPUAccelerator.parse_devices([7])
    with pytest.raises(MisconfigurationException, match="Explicit TPU device indices"):
        TPUAccelerator.parse_devices([1, 3])
    with pytest.raises(MisconfigurationException, match="Explicit TPU device indices"):
        TPUAccelerator.parse_devices("0,2")
    with pytest.raises(ValueError, match="Could not parse the selected TPU devices"):
        TPUAccelerator.parse_devices("invalid")
    with pytest.raises(ValueError, match="must be positive or -1"):
        TPUAccelerator.parse_devices(-2)


def test_torch_tpu_parse_devices_torchelastic_worker(monkeypatch, torch_tpu_available):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "is_torchelastic_launched", lambda: True)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    assert TPUAccelerator.auto_device_count() == 1
    assert TPUAccelerator.parse_devices(4) == [0, 1, 2, 3]
    assert TPUAccelerator.parse_devices([0, 1]) == [0, 1]

    for invalid_value in ("", "0", "-1", "invalid"):
        monkeypatch.setenv("LOCAL_WORLD_SIZE", invalid_value)
        assert TPUAccelerator.auto_device_count() == 1

    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert TPUAccelerator.auto_device_count() == 4
    assert TPUAccelerator.parse_devices(-1) == [0, 1, 2, 3]

    # LOCAL_WORLD_SIZE should only be consulted for torchelastic workers in single-device mode.
    monkeypatch.setattr(torch.distributed, "is_torchelastic_launched", lambda: False)
    assert TPUAccelerator.auto_device_count() == 1


@mock.patch("lightning.fabric.accelerators.cuda.num_cuda_devices", return_value=0)
@mock.patch("lightning.fabric.accelerators.mps.MPSAccelerator.is_available", return_value=False)
@pytest.mark.parametrize("devices", ["auto", -1])
def test_connector_torchtpu_torchelastic_selects_ddp(_mps_mock, _cuda_mock, monkeypatch, torch_tpu_available, devices):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "is_torchelastic_launched", lambda: True)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")

    connector = _Connector(accelerator="tpu", devices=devices)
    assert isinstance(connector.accelerator, TPUAccelerator)
    assert isinstance(connector.strategy, DDPStrategy)
    assert connector.strategy.num_processes == 4
    assert connector.strategy.parallel_devices == [torch.device("tpu", 0)] * 4


def test_torch_tpu_get_parallel_devices(torch_tpu_available):
    parallel = TPUAccelerator.get_parallel_devices(4)
    assert parallel == [torch.device("tpu", 0)] * 4
    with pytest.raises(ValueError, match="`devices` cannot be 0"):
        TPUAccelerator.get_parallel_devices(0)


@mock.patch("lightning.fabric.accelerators.cuda.num_cuda_devices", return_value=0)
@mock.patch("lightning.fabric.accelerators.mps.MPSAccelerator.is_available", return_value=False)
def test_connector_uses_torchtpu_for_tpu_and_auto(_mps_mock, _cuda_mock, torch_tpu_available):
    connector = _Connector(accelerator="auto", devices=1)
    assert isinstance(connector.accelerator, TPUAccelerator)
    assert isinstance(connector.strategy, SingleDeviceStrategy)
    assert connector.strategy.root_device == torch.device("tpu", 0)

    connector_tpu = _Connector(accelerator="tpu", devices=4)
    assert isinstance(connector_tpu.accelerator, TPUAccelerator)
    assert isinstance(connector_tpu.strategy, DDPStrategy)
    assert connector_tpu.strategy.num_processes == 4
    assert connector_tpu.strategy.parallel_devices == [torch.device("tpu", 0)] * 4


@mock.patch("lightning.fabric.accelerators.cuda.num_cuda_devices", return_value=0)
@mock.patch("lightning.fabric.accelerators.mps.MPSAccelerator.is_available", return_value=False)
def test_connector_torchtpu_precision_and_strategy_validation(_mps_mock, _cuda_mock, torch_tpu_available):
    connector = _Connector(accelerator="tpu", devices=1, precision="bf16-mixed")
    assert isinstance(connector.precision, MixedPrecision)
    assert connector.precision.device == "tpu"

    with pytest.raises(ValueError, match="precision='16-mixed'.*not supported on TPU"):
        _Connector(accelerator="tpu", devices=1, precision="16-mixed")
    with pytest.raises(ValueError, match="DataParallelStrategy.*not supported on TPU"):
        _Connector(accelerator="tpu", devices=2, strategy="dp")
    with pytest.raises(ValueError, match="DeepSpeed is not supported on TPU"):
        _Connector(accelerator="tpu", devices=2, strategy="deepspeed")


def test_ddp_setup_module_skips_cuda_streams_and_device_ids_for_tpu(monkeypatch, torch_tpu_available):
    strategy = DDPStrategy(
        accelerator=TPUAccelerator(),
        parallel_devices=[torch.device("tpu", 0), torch.device("tpu", 0)],
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", mock.Mock(side_effect=AssertionError("CUDA called")))
    ddp_cls = mock.Mock()
    monkeypatch.setattr("lightning.fabric.strategies.ddp.DistributedDataParallel", ddp_cls)
    module = torch.nn.Linear(2, 2)
    strategy.setup_module(module)
    ddp_cls.assert_called_once_with(module=module, device_ids=None)


def test_prepare_tpu_distributed_launch_sets_env(monkeypatch, torch_tpu_available):
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    calls = []

    def fake_set_tpu_launch_env(*, nproc_per_node, nnodes=None):
        calls.append((nproc_per_node, nnodes))

    torch_tpu_available.distributed.set_tpu_launch_env = fake_set_tpu_launch_env
    _prepare_tpu_distributed_launch(TPUAccelerator(), num_processes=4, num_nodes=1)
    assert calls == [(4, None)]

    # Calling again even with TORCH_TPU_SLICEBUILDER_ADDRESSES pinned still forwards to idempotent set_tpu_launch_env.
    monkeypatch.setenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", "localhost:1234")
    _prepare_tpu_distributed_launch(TPUAccelerator(), num_processes=1, num_nodes=2)
    assert calls == [(4, None), (1, 2)]

    # Single-chip single-node skips distributed launch env setup.
    _prepare_tpu_distributed_launch(TPUAccelerator(), num_processes=1, num_nodes=1)
    assert len(calls) == 2


def test_cli_torchtpu_num_processes_and_launch(monkeypatch, torch_tpu_available, tmp_path):
    script = tmp_path / "train.py"
    script.touch()
    calls = []

    def fake_set_tpu_launch_env(*, nproc_per_node, nnodes=None):
        calls.append((nproc_per_node, nnodes))

    torch_tpu_available.distributed.set_tpu_launch_env = fake_set_tpu_launch_env
    assert cli._get_num_processes("tpu", "4") == 4
    assert cli._get_num_processes("tpu", "auto") == 1

    torchrun_mock = mock.Mock()
    monkeypatch.setitem(sys.modules, "torch.distributed.run", torchrun_mock)
    monkeypatch.delenv("TORCH_TPU_SLICEBUILDER_ADDRESSES", raising=False)
    with mock.patch.dict(os.environ, {}, clear=True), pytest.raises(SystemExit) as ex:
        cli._run.main([str(script), "--accelerator", "tpu", "--devices", "4"])
    assert ex.value.code == 0
    assert calls == [(4, None)]
    torchrun_mock.main.assert_called_once()

    with mock.patch.dict(os.environ, {}, clear=True), pytest.raises(SystemExit) as ex:
        cli._run.main([str(script), "--accelerator", "tpu", "--devices", "1", "--num-nodes", "2"])
    assert ex.value.code == 0
    assert calls == [(4, None), (1, 2)]
