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
import collections
import logging
import os
from copy import deepcopy
from unittest import mock
from unittest.mock import call, patch

import pytest
import torch
from torch import nn

from lightning.fabric.utilities.imports import _IS_WINDOWS
from lightning.pytorch import Trainer
from lightning.pytorch.accelerators import AcceleratorRegistry, CPUAccelerator, TPUAccelerator
from lightning.pytorch.core.saving import _default_map_location
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.plugins import MixedPrecision
from lightning.pytorch.strategies import DDPStrategy, SingleDeviceStrategy
from lightning.pytorch.trainer.setup import _log_device_info
from lightning.pytorch.utilities import find_shared_parameters
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from tests_pytorch.helpers.runif import RunIf
from tests_pytorch.trainer.connectors.test_accelerator_connector import DeviceMock
from tests_pytorch.trainer.optimization.test_manual_optimization import assert_emtpy_grad


def test_pytorch_torch_tpu_registry_entry():
    available = AcceleratorRegistry.available_accelerators()
    assert {"cpu", "cuda", "mps", "tpu"}.issubset(available)
    assert AcceleratorRegistry["tpu"]["accelerator"] is TPUAccelerator
    assert isinstance(AcceleratorRegistry.get("tpu"), TPUAccelerator)


def test_pytorch_torch_tpu_setup_device_and_stats(monkeypatch, torch_tpu_available):
    acc = TPUAccelerator()
    with pytest.raises(MisconfigurationException, match="Device should be TPU"):
        acc.setup_device(torch.device("cpu"))

    device = torch.device("tpu", 0)
    acc.setup_device(device)
    torch.accelerator.set_device_index.assert_called_once_with(device)

    torch.accelerator.memory_stats.return_value = {"allocated_bytes.all.current": 1024}
    assert acc.get_device_stats(device) == {"allocated_bytes.all.current": 1024}
    torch.accelerator.memory_stats.assert_called_once_with(device)

    monkeypatch.delattr(torch.accelerator, "memory_stats", raising=False)
    assert acc.get_device_stats(device) == {}


def test_trainer_uses_torchtpu_for_tpu_and_auto(torch_tpu_available, cuda_count_0, mps_count_0):
    trainer_auto = Trainer(accelerator="auto", devices=1)
    assert isinstance(trainer_auto.accelerator, TPUAccelerator)
    assert isinstance(trainer_auto.strategy, SingleDeviceStrategy)
    assert trainer_auto.strategy.root_device == torch.device("tpu", 0)

    trainer_ddp = Trainer(accelerator="tpu", devices=4)
    assert isinstance(trainer_ddp.accelerator, TPUAccelerator)
    assert isinstance(trainer_ddp.strategy, DDPStrategy)
    assert trainer_ddp.strategy.parallel_devices == [torch.device("tpu", 0)] * 4


@pytest.mark.parametrize("devices", ["auto", -1])
def test_trainer_torchtpu_torchelastic_selects_ddp(
    monkeypatch, torch_tpu_available, cuda_count_0, mps_count_0, devices
):
    monkeypatch.setattr(torch.accelerator, "device_count", lambda: 1)
    monkeypatch.setattr(torch.distributed, "is_torchelastic_launched", lambda: True)
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("WORLD_SIZE", "4")
    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
    monkeypatch.setenv("MASTER_PORT", "29500")

    trainer = Trainer(accelerator="tpu", devices=devices)
    assert isinstance(trainer.accelerator, TPUAccelerator)
    assert isinstance(trainer.strategy, DDPStrategy)
    assert trainer.strategy.parallel_devices == [torch.device("tpu", 0)] * 4


def test_trainer_torchtpu_mixed_precision_strategy_and_device_info(
    caplog, torch_tpu_available, cuda_count_0, mps_count_0
):
    trainer = Trainer(accelerator="tpu", devices=1, precision="bf16-mixed")
    assert isinstance(trainer.precision_plugin, MixedPrecision)
    assert trainer.precision_plugin.device == "tpu"

    with caplog.at_level(logging.INFO):
        _log_device_info(trainer)
    assert "TPU available: True, using: 1 TPU cores" in caplog.text

    with pytest.raises(MisconfigurationException, match="precision='16-mixed'.*not supported on TPU"):
        Trainer(accelerator="tpu", devices=1, precision="16-mixed")
    with pytest.raises(MisconfigurationException, match="DeepSpeed is not supported on TPU"):
        Trainer(accelerator="tpu", devices=2, strategy="deepspeed")


def test_pytorch_ddp_setup_model_skips_cuda_streams_and_device_ids_for_tpu(monkeypatch, torch_tpu_available):
    strategy = DDPStrategy(
        accelerator=TPUAccelerator(),
        parallel_devices=[torch.device("tpu", 0), torch.device("tpu", 0)],
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", mock.Mock(side_effect=AssertionError("CUDA called")))
    ddp_cls = mock.Mock()
    monkeypatch.setattr("lightning.pytorch.strategies.ddp.DistributedDataParallel", ddp_cls)
    module = torch.nn.Linear(2, 2)
    strategy._setup_model(module)
    ddp_cls.assert_called_once_with(module=module, device_ids=None)


def test_default_map_location_maps_tpu_to_cpu_when_unavailable(monkeypatch):
    monkeypatch.setattr(TPUAccelerator, "is_available", staticmethod(lambda: False))
    storage = mock.Mock()
    storage.cpu.return_value = "cpu_storage"
    assert _default_map_location(storage, "tpu:0") == "cpu_storage"

    monkeypatch.setattr(TPUAccelerator, "is_available", staticmethod(lambda: True))
    assert _default_map_location(storage, "tpu:0") is None


@RunIf(skip_windows=True)
def test_accelerator_cpu_when_tpu_available(torch_tpu_available):
    assert TPUAccelerator.is_available()
    trainer = Trainer(accelerator="cpu", devices=8)
    assert isinstance(trainer.accelerator, CPUAccelerator)


@RunIf(skip_windows=True)
@pytest.mark.parametrize(("accelerator", "devices"), [("auto", 8), ("auto", "auto"), ("tpu", "auto")])
def test_accelerator_tpu_auto_and_devices(accelerator, devices, torch_tpu_available, cuda_count_0, mps_count_0):
    assert TPUAccelerator.is_available()

    trainer = Trainer(accelerator=accelerator, devices=devices)
    assert isinstance(trainer.accelerator, TPUAccelerator)
    assert isinstance(trainer.strategy, DDPStrategy)
    assert trainer.strategy.parallel_devices is not None
    assert len(trainer.strategy.parallel_devices) == 8


def test_warning_if_tpus_not_used(torch_tpu_available, cuda_count_0, mps_count_0):
    with pytest.warns(UserWarning, match="TPU available but not used"):
        Trainer(accelerator="cpu")


@pytest.mark.parametrize(
    ("devices", "expected_count"),
    [
        (1, 1),
        (8, 8),
        ("8", 8),
        ([0], 1),
        ("0,", 1),
        ([0, 1], 2),
        ("0,1", 2),
    ],
)
@RunIf(min_python="3.10")  # mocking issue
def test_trainer_config_device_ids(devices, expected_count, torch_tpu_available, monkeypatch):
    device_mock = DeviceMock()
    monkeypatch.setattr(torch, "device", device_mock)
    if _IS_WINDOWS:
        # simulate fork support on windows
        monkeypatch.setattr(torch.multiprocessing, "get_all_start_methods", lambda: ["fork", "spawn"])

    trainer = Trainer(accelerator="tpu", devices=devices)
    assert device_mock.mock_calls == [call("tpu", 0)] * expected_count
    assert len(trainer.device_ids) == expected_count
    assert trainer.num_devices == expected_count


class _WeightSharingModule(BoringModel):
    def __init__(self):
        super(BoringModel, self).__init__()
        self.layer_1 = nn.Linear(32, 10, bias=False)
        self.layer_2 = nn.Linear(10, 32, bias=False)
        self.layer_3 = nn.Linear(32, 10, bias=False)
        self.layer_3.weight = self.layer_1.weight

    def forward(self, x):
        x = self.layer_1(x)
        x = self.layer_2(x)
        return self.layer_3(x)


class _ManualOptimizationModel(BoringModel):
    def __init__(self):
        super().__init__()
        self.automatic_optimization = False
        self.count = 0
        self.called = collections.defaultdict(int)

    @property
    def should_update(self):
        return self.count % 2 == 0

    def on_train_batch_start(self, batch, batch_idx):
        self.called["on_train_batch_start"] += 1
        self.weight_before = self.layer.weight.clone()

    def training_step(self, batch, batch_idx):
        self.called["training_step"] += 1
        opt = self.optimizers()
        loss = self.step(batch)

        if self.should_update:
            self.manual_backward(loss)
            opt.step()
            opt.zero_grad()
        return loss

    def on_train_batch_end(self, *_):
        self.called["on_train_batch_end"] += 1
        after_before = self.layer.weight.clone()
        if self.should_update:
            assert not torch.equal(self.weight_before, after_before), self.count
        else:
            assert torch.equal(self.weight_before, after_before)
        assert_emtpy_grad(self.layer.weight.grad)
        self.count += 1

    def on_train_start(self):
        opt = self.optimizers()
        self.opt_step_patch = patch.object(opt, "step", wraps=opt.step)
        self.opt_step_mock = self.opt_step_patch.start()

    def on_train_end(self):
        assert self.called["training_step"] == 3
        assert self.called["on_train_batch_start"] == 3
        assert self.called["on_train_batch_end"] == 3

        self.opt_step_patch.stop()
        assert self.opt_step_mock.call_count == 2


class _SubModule(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.layer = layer

    def forward(self, x):
        return self.layer(x)


class _NestedModule(BoringModel):
    def __init__(self):
        super(BoringModel, self).__init__()
        self.layer = nn.Linear(32, 10, bias=False)
        self.net_a = _SubModule(self.layer)
        self.layer_2 = nn.Linear(10, 32, bias=False)
        self.net_b = _SubModule(self.layer)

    def forward(self, x):
        x = self.net_a(x)
        x = self.layer_2(x)
        return self.net_b(x)


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_resume_training_on_cpu(tmp_path):
    """Checks if training can be resumed from a saved checkpoint on CPU."""
    model = BoringModel()
    trainer = Trainer(max_epochs=1, accelerator="tpu", devices="auto", default_root_dir=tmp_path)
    trainer.fit(model)

    if trainer.world_size != trainer.num_devices:
        # Multi-node filesystems may not share checkpoints with non-zero ranks.
        return

    trainer.strategy.barrier()
    if trainer.is_global_zero:
        model_path = trainer.checkpoint_callback.best_model_path

        ckpt_cpu = torch.load(model_path, map_location="cpu", weights_only=True)
        weight_tensor = next(iter(ckpt_cpu["state_dict"].values()))
        assert weight_tensor.device == torch.device("cpu")

        cpu_trainer = Trainer(
            accelerator="cpu",
            devices=1,
            max_epochs=2,
            default_root_dir=tmp_path / "cpu_resume",
        )
        cpu_trainer.fit(BoringModel(), ckpt_path=model_path)
        assert cpu_trainer.current_epoch == 2
    trainer.strategy.barrier()


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_if_test_works_after_train(tmp_path):
    """Ensure that .test() works after .fit()."""
    model = BoringModel()
    trainer = Trainer(max_epochs=1, accelerator="tpu", devices="auto", default_root_dir=tmp_path, fast_dev_run=True)
    trainer.fit(model)
    out = trainer.test(model)
    assert len(out) == 1


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_manual_optimization_tpus(tmp_path):
    model = _ManualOptimizationModel()
    model_copy = deepcopy(model)

    trainer = Trainer(
        max_epochs=1,
        default_root_dir=tmp_path,
        limit_train_batches=3,
        limit_test_batches=0,
        limit_val_batches=0,
        accelerator="tpu",
        devices="auto",
    )
    trainer.fit(model)

    for param, param_copy in zip(model.parameters(), model_copy.parameters()):
        assert not torch.equal(param.cpu().data, param_copy.data)


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_auto_parameters_tying_tpus(tmp_path):
    model = _WeightSharingModule()
    shared_params = find_shared_parameters(model)

    assert shared_params[0] == ["layer_1.weight", "layer_3.weight"]

    trainer = Trainer(default_root_dir=tmp_path, limit_train_batches=3, accelerator="tpu", devices="auto", max_epochs=1)
    trainer.fit(model)

    assert torch.equal(model.layer_1.weight, model.layer_3.weight)


@RunIf(tpu=True, standalone=True)
@mock.patch.dict(os.environ, os.environ.copy(), clear=True)
def test_auto_parameters_tying_tpus_nested_module(tmp_path):
    model = _NestedModule()
    trainer = Trainer(default_root_dir=tmp_path, limit_train_batches=3, accelerator="tpu", devices="auto", max_epochs=1)
    trainer.fit(model)

    assert torch.all(torch.eq(model.net_a.layer.weight, model.net_b.layer.weight))
