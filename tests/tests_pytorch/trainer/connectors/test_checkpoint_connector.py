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
from unittest.mock import ANY, Mock

import pytest
import torch
from torch.utils.data import DataLoader

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import (
    BatchSizeFinder,
    Callback,
    GradientAccumulationScheduler,
    LearningRateFinder,
    ModelCheckpoint,
    OnExceptionCheckpoint,
)
from lightning.pytorch.demos.boring_classes import BoringModel, RandomDataset
from lightning.pytorch.plugins.precision import MixedPrecision
from lightning.pytorch.trainer.states import TrainerFn
from lightning.pytorch.utilities.migration.utils import _set_version


def test_preloaded_checkpoint_lifecycle(tmp_path):
    """Tests that the preloaded checkpoint contents gets cleared from memory when it is not required anymore."""
    model = BoringModel()
    trainer = Trainer(default_root_dir=tmp_path, max_steps=1)
    trainer.fit(model)

    connector = trainer._checkpoint_connector

    assert not connector._ckpt_path
    assert not connector._loaded_checkpoint

    connector.resume_start()
    assert not connector._ckpt_path
    assert not connector._loaded_checkpoint
    connector.resume_end()
    assert not connector._ckpt_path
    assert not connector._loaded_checkpoint

    ckpt_path = trainer.checkpoint_callback.best_model_path
    trainer = Trainer(default_root_dir=tmp_path, max_steps=2)
    connector = trainer._checkpoint_connector
    connector.resume_start(ckpt_path)
    assert connector._ckpt_path == ckpt_path
    assert connector._loaded_checkpoint
    assert isinstance(connector._loaded_checkpoint, dict)
    trainer.state.fn = TrainerFn.FITTING
    connector.resume_end()
    # not cleared until next restoration, as the user might access it through `trainer.ckpt_path`
    assert connector._ckpt_path == ckpt_path
    assert not connector._loaded_checkpoint

    # a checkpoint left pending by a run that stopped before `resume_end` is dropped by the next run
    connector.resume_start(ckpt_path)
    connector.resume_start()
    assert not connector._loaded_checkpoint


@mock.patch("lightning.fabric.plugins.environments.slurm.SLURMEnvironment.detect", return_value=True)
def test_hpc_restore_attempt(_, tmp_path):
    """Test that restore() attempts to restore the hpc_ckpt with highest priority."""
    model = BoringModel()
    trainer = Trainer(default_root_dir=tmp_path, max_steps=1, enable_checkpointing=False, logger=False)
    trainer.fit(model)

    hpc_ckpt_path = tmp_path / "hpc_ckpt_3.ckpt"
    trainer.save_checkpoint(hpc_ckpt_path)
    assert os.listdir(tmp_path) == ["hpc_ckpt_3.ckpt"]

    # set weights to zero
    for param in model.parameters():
        torch.nn.init.constant_(param, 0)

    # case 1: restore hpc first, no explicit resume path provided
    trainer = Trainer(default_root_dir=tmp_path, max_steps=2, enable_checkpointing=False, logger=False)
    trainer.fit(model)

    for param in model.parameters():
        assert param.abs().sum() > 0
        torch.nn.init.constant_(param, 0)

    # case 2: explicit resume path provided, file not found
    trainer = Trainer(default_root_dir=tmp_path, max_steps=3)

    with pytest.raises(FileNotFoundError, match="Checkpoint file not found: not existing"):
        trainer.fit(model, ckpt_path="not existing")


def test_hpc_max_ckpt_version(tmp_path):
    """Test that the _CheckpointConnector is able to find the hpc checkpoint file with the highest version."""
    model = BoringModel()
    trainer = Trainer(default_root_dir=tmp_path, max_steps=1)
    trainer.fit(model)
    trainer.save_checkpoint(tmp_path / "hpc_ckpt.ckpt")
    trainer.save_checkpoint(tmp_path / "hpc_ckpt_0.ckpt")
    trainer.save_checkpoint(tmp_path / "hpc_ckpt_3.ckpt")
    trainer.save_checkpoint(tmp_path / "hpc_ckpt_33.ckpt")

    assert trainer._checkpoint_connector._hpc_resume_path == str(tmp_path / "hpc_ckpt_33.ckpt")
    assert trainer._checkpoint_connector._CheckpointConnector__max_ckpt_version_in_folder(tmp_path) == 33
    assert (
        trainer._checkpoint_connector._CheckpointConnector__max_ckpt_version_in_folder(tmp_path / "not" / "existing")
        is None
    )


def test_ckpt_for_fsspec():
    """Test that the _CheckpointConnector is able to write to fsspec file systems."""
    model = BoringModel()
    # hardcoding dir since `tmp_path` can be windows path
    trainer = Trainer(
        default_root_dir="memory://test_ckpt_for_fsspec", limit_train_batches=1, limit_val_batches=1, max_epochs=1
    )
    trainer.fit(model)
    trainer.save_checkpoint("memory://test_ckpt_for_fsspec/hpc_ckpt.ckpt")
    trainer.save_checkpoint("memory://test_ckpt_for_fsspec/hpc_ckpt_0.ckpt")
    trainer.save_checkpoint("memory://test_ckpt_for_fsspec/hpc_ckpt_3.ckpt")
    trainer.save_checkpoint("memory://test_ckpt_for_fsspec/hpc_ckpt_33.ckpt")

    assert trainer._checkpoint_connector._hpc_resume_path == "memory://test_ckpt_for_fsspec/hpc_ckpt_33.ckpt"
    assert (
        trainer._checkpoint_connector._CheckpointConnector__max_ckpt_version_in_folder("memory://test_ckpt_for_fsspec")
        == 33
    )
    assert (
        trainer._checkpoint_connector._CheckpointConnector__max_ckpt_version_in_folder("memory://not_existing") is None
    )


def test_loops_restore(tmp_path):
    """Test that required loop state_dict is loaded correctly by checkpoint connector."""
    model = BoringModel()
    checkpoint_callback = ModelCheckpoint(dirpath=tmp_path, save_last=True)
    trainer_args = {
        "default_root_dir": tmp_path,
        "max_epochs": 1,
        "limit_train_batches": 1,
        "limit_val_batches": 1,
        "logger": False,
        "callbacks": [checkpoint_callback],
        "num_sanity_val_steps": 0,
    }
    trainer = Trainer(**trainer_args)
    trainer.fit(model)

    ckpt_path = str(tmp_path / "last.ckpt")

    trainer = Trainer(**trainer_args)
    trainer.strategy.connect(model)

    trainer_fns = list(TrainerFn)
    for fn in trainer_fns:
        trainer_fn = getattr(trainer, f"{fn.value}_loop")
        trainer_fn.load_state_dict = mock.Mock()

    for fn in trainer_fns:
        trainer.state.fn = fn
        trainer._checkpoint_connector.resume_start(ckpt_path)
        trainer._checkpoint_connector.restore_loops()

        trainer_loop = getattr(trainer, f"{fn.value}_loop")
        trainer_loop.load_state_dict.assert_called()
        trainer_loop.load_state_dict.reset_mock()

        for fn2 in trainer_fns:
            if fn2 != fn:
                trainer_loop2 = getattr(trainer, f"{fn2.value}_loop")
                trainer_loop2.load_state_dict.assert_not_called()


def test_stateful_trainer_ckpt_path_support(tmp_path):
    """Tests support for the pattern used by NeMo's experiment manager."""
    model = BoringModel()

    # dummy ckpt data
    ckpt_data = {"state_dict": model.state_dict(), "optimizer_states": {}, "lr_schedulers": {}}
    _set_version(ckpt_data, "2.0.0")

    # save a "checkpoint"
    ckpt_path = tmp_path / "foo.ckpt"
    torch.save(ckpt_data, ckpt_path)

    # mock model checkpoint instance that has saved a last checkpoint
    model_checkpoint = Mock(spec=ModelCheckpoint)
    last_path = tmp_path / "last.ckpt"
    torch.save(ckpt_data, last_path)
    model_checkpoint._find_last_checkpoints.return_value = {last_path}

    trainer = Trainer(default_root_dir=tmp_path, fast_dev_run=True, callbacks=model_checkpoint)

    # set the ckpt path statefully
    trainer.ckpt_path = ckpt_path
    trainer.fit(model)
    assert trainer.ckpt_path == ckpt_path  # not automatically cleaned
    assert trainer._checkpoint_connector._user_managed

    # now conflict with ckpt_path functionally
    with pytest.warns(UserWarning, match="trainer.ckpt_path =.*but then you passed"):
        trainer.fit(model, ckpt_path="last")
    assert trainer.ckpt_path == last_path
    assert not trainer._checkpoint_connector._user_managed

    # mock model checkpoint instance that has saved a last checkpoint
    best_path = tmp_path / "best.ckpt"
    torch.save(ckpt_data, best_path)
    model_checkpoint.best_model_path = best_path

    # `trainer.test` will use this over "best" if statefully set
    trainer.ckpt_path = ckpt_path
    trainer.test()
    assert trainer.ckpt_path == ckpt_path

    # ckpt_path = "best" still works if it's reset
    trainer.ckpt_path = None
    # the state is cleared
    assert trainer._checkpoint_connector._ckpt_path is None
    assert not trainer._checkpoint_connector._user_managed
    trainer.test()
    assert trainer.ckpt_path == best_path


@pytest.mark.parametrize(("strict_loading", "expected"), [(None, True), (True, True), (False, False)])
def test_strict_loading(strict_loading, expected, tmp_path):
    """Test that the connector respects the `LightningModule.strict_loading` setting."""
    model = BoringModel()
    trainer = Trainer(default_root_dir=tmp_path, barebones=True, max_steps=1)
    trainer.fit(model)
    trainer.save_checkpoint(tmp_path / "checkpoint.ckpt")

    model = BoringModel()
    model.strict_loading = strict_loading
    model.load_state_dict = Mock()

    trainer = Trainer(default_root_dir=tmp_path, barebones=True, max_steps=2)
    trainer.fit(model, ckpt_path=(tmp_path / "checkpoint.ckpt"))
    model.load_state_dict.assert_called_once_with(ANY, strict=expected)


@pytest.mark.parametrize("trainer_fn", ["validate", "test", "predict"])
def test_restore_callbacks_in_non_fit_phases(tmp_path, trainer_fn):
    """Test that callbacks are properly restored in non-fit phases."""

    class TestCallback(Callback):
        def __init__(self):
            self.restored = False

        def on_load_checkpoint(self, trainer, pl_module, checkpoint):
            if "callbacks" in checkpoint:
                callback_state = checkpoint["callbacks"][self.__class__.__name__]
                self.restored = callback_state["restored"]

        def state_dict(self):
            return {"restored": self.restored}

        def on_save_checkpoint(self, trainer, pl_module, checkpoint):
            checkpoint["callbacks"] = checkpoint.get("callbacks", {})
            checkpoint["callbacks"][self.__class__.__name__] = self.state_dict()

    # First create and train a model with the callback
    callback = TestCallback()
    model = BoringModel()
    trainer = Trainer(default_root_dir=tmp_path, callbacks=[callback], max_steps=1)
    trainer.fit(model)

    # Set the callback state to True before saving
    callback.restored = True
    ckpt_path = tmp_path / "checkpoint.ckpt"
    trainer.save_checkpoint(ckpt_path)

    # Now create new instances and test restoration
    new_callback = TestCallback()
    new_model = BoringModel()
    assert not new_callback.restored  # Should start False

    new_trainer = Trainer(default_root_dir=tmp_path, callbacks=[new_callback])

    # Connect the model and restore callbacks before evaluation
    new_trainer.strategy.connect(new_model)
    new_trainer._checkpoint_connector.resume_start(ckpt_path)
    new_trainer._checkpoint_connector.restore_callbacks()

    # Run the evaluation phase (validate/test/predict)
    fn = getattr(new_trainer, trainer_fn)
    fn(new_model, ckpt_path=ckpt_path)

    assert new_callback.restored  # Should be True after loading the checkpoint


@pytest.mark.parametrize(
    "tuner_callback",
    [
        pytest.param(lambda: LearningRateFinder(num_training_steps=4, early_stop_threshold=None), id="lr_finder"),
        pytest.param(lambda: BatchSizeFinder(init_val=2, max_val=2, steps_per_trial=1), id="batch_size_finder"),
    ],
)
def test_resume_with_tuner_callback_restores_training_state(tmp_path, tuner_callback):
    """Test that the tuner callbacks, which restore their own checkpoint in `on_fit_start`, do not drop the training
    state of the checkpoint passed to `fit`."""

    class Model(BoringModel):
        def __init__(self):
            super().__init__()
            self.lr, self.batch_size = 0.1, 2

        def train_dataloader(self):
            return DataLoader(RandomDataset(32, 8), batch_size=self.batch_size)

        def configure_optimizers(self):
            optimizer = torch.optim.Adam(self.parameters(), lr=self.lr)
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=1)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "interval": "step"}}

    class Probe(Callback):
        def on_train_start(self, trainer, pl_module):
            scheduler = trainer.lr_scheduler_configs[0].scheduler
            optimizer_state = trainer.optimizers[0].state
            self.state = (trainer.current_epoch, trainer.global_step, bool(optimizer_state), scheduler.last_epoch)

    kwargs = {"default_root_dir": tmp_path, "limit_val_batches": 0, "logger": False, "enable_progress_bar": False}
    trainer = Trainer(max_epochs=2, **kwargs)
    trainer.fit(Model())
    ckpt_path = trainer.checkpoint_callback.best_model_path

    probe = Probe()
    trainer = Trainer(max_epochs=3, callbacks=[tuner_callback(), probe], **kwargs)
    trainer.fit(Model(), ckpt_path=ckpt_path)
    assert probe.state == (2, 8, True, 8)
    assert trainer.global_step == 12
    assert trainer.ckpt_path == ckpt_path


@pytest.mark.parametrize("filename", ["step=1.ckpt", "batch.ckpt"])
def test_resume_with_accumulated_gradients(tmp_path, filename):
    """A checkpoint after batch three must carry its gradient into the second optimizer step."""

    class Model(BoringModel):
        def __init__(self):
            super().__init__()
            self.layer = torch.nn.Linear(1, 1, bias=False)
            torch.nn.init.zeros_(self.layer.weight)
            self.gradients = []

        def on_before_optimizer_step(self, optimizer):
            self.gradients.append(self.layer.weight.grad.item())

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 2:
                self.trainer.save_checkpoint(tmp_path / "batch.ckpt")
                self.trainer.save_checkpoint(tmp_path / "weights.ckpt", weights_only=True)

    def fit(ckpt_path=None):
        model = Model()
        trainer = Trainer(
            accelerator="cpu",
            max_epochs=1,
            accumulate_grad_batches=2,
            val_check_interval=0.5,
            num_sanity_val_steps=0,
            callbacks=[ModelCheckpoint(dirpath=tmp_path, filename="{step}", save_top_k=-1)],
            enable_progress_bar=False,
            enable_model_summary=False,
            logger=False,
        )
        # Identical batches isolate gradient restoration from the dataloader position.
        trainer.fit(model, DataLoader(torch.ones(6, 1)), DataLoader(torch.ones(1, 1)), ckpt_path=ckpt_path)
        return model

    uninterrupted = fit()
    resumed = fit(tmp_path / filename)
    assert resumed.gradients == uninterrupted.gradients[1:]
    torch.testing.assert_close(resumed.layer.weight, uninterrupted.layer.weight)
    assert "accumulated_gradients" not in torch.load(tmp_path / "step=3.ckpt", weights_only=True)
    assert "accumulated_gradients" not in torch.load(tmp_path / "weights.ckpt", weights_only=True)


def test_accumulated_gradients_skip_frozen_parameters(tmp_path):
    """Freezing a parameter on resume must prevent even the first optimizer step from updating it."""
    path = tmp_path / "mid.ckpt"

    class Model(BoringModel):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 2:
                self.trainer.save_checkpoint(path)

    def fit(model, ckpt_path=None):
        trainer = Trainer(
            accelerator="cpu",
            max_epochs=1,
            accumulate_grad_batches=2,
            limit_val_batches=0,
            enable_checkpointing=False,
            logger=False,
        )
        trainer.fit(model, DataLoader(torch.ones(4, 32)), ckpt_path=ckpt_path)

    uninterrupted = Model()
    fit(uninterrupted)
    saved_weight = torch.load(path, weights_only=True)["state_dict"]["layer.weight"]
    resumed = Model()
    resumed.layer.weight.requires_grad_(False)
    fit(resumed, path)

    assert torch.equal(resumed.layer.weight, saved_weight)
    assert torch.equal(resumed.layer.bias, uninterrupted.layer.bias)


def test_missing_accumulated_gradients(tmp_path):
    """Parallel strategies cannot save rank-local gradients. Older checkpoints also lack these gradients."""
    trainer = Trainer(accelerator="cpu", devices=2, strategy="ddp", accumulate_grad_batches=2, logger=False)
    trainer.strategy.connect(BoringModel())
    trainer.state.fn = TrainerFn.FITTING
    trainer.fit_loop.epoch_loop.batch_progress.increment_by(3)
    with pytest.warns(UserWarning, match="DDPStrategy does not support"):
        trainer.save_checkpoint(tmp_path / "parallel.ckpt")
    assert "accumulated_gradients" not in torch.load(tmp_path / "parallel.ckpt", weights_only=True)

    trainer = Trainer(accelerator="cpu", accumulate_grad_batches=2, logger=False)
    trainer.strategy.connect(BoringModel())
    trainer.state.fn = TrainerFn.FITTING
    with pytest.warns(UserWarning, match="checkpoint does not contain accumulated gradients"):
        trainer._checkpoint_connector.restore(tmp_path / "parallel.ckpt")


def _fit_with_accumulation(tmp_path, precision="32-true", factor=2, resume=False, **kwargs):
    class Model(BoringModel):
        def on_train_start(self):
            self.had_gradient = self.layer.weight.grad is not None
            self.gradients = []

        def training_step(self, batch, batch_idx):
            return (self.layer.weight - batch).square().mean()

        def on_before_optimizer_step(self, optimizer):
            self.gradients.append(self.layer.weight.grad.item())

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if batch_idx == 2:
                self.trainer.save_checkpoint(tmp_path / "mid.ckpt")

    if precision == "16-mixed":
        scaler = torch.amp.GradScaler("cpu", init_scale=128 if resume else 65536)
        kwargs["plugins"] = MixedPrecision(precision, "cpu", scaler=scaler)
    elif "plugins" not in kwargs:
        kwargs["precision"] = precision
    trainer = Trainer(
        accelerator="cpu",
        devices=1,
        max_epochs=1,
        accumulate_grad_batches=factor,
        limit_val_batches=0,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        logger=False,
        **kwargs,
    )
    model = Model()
    model.layer = torch.nn.Linear(1, 1, bias=False)
    torch.nn.init.zeros_(model.layer.weight)
    trainer.fit(model, DataLoader(torch.ones(6, 1)), ckpt_path=tmp_path / "mid.ckpt" if resume else None)
    return model


@pytest.mark.parametrize("precision", ["32-true", "bf16-mixed", "16-mixed"])
def test_accumulated_gradients_precision(tmp_path, precision):
    uninterrupted = _fit_with_accumulation(tmp_path, precision)
    resumed = _fit_with_accumulation(tmp_path, precision, resume=True)
    assert resumed.gradients == uninterrupted.gradients[1:]
    assert torch.equal(resumed.layer.weight, uninterrupted.layer.weight)

    targets = ["32-true", "bf16-mixed"] if precision == "16-mixed" else ["16-mixed"]
    for target in targets:
        with pytest.warns(UserWarning, match="precision"):
            changed = _fit_with_accumulation(tmp_path, target, resume=True)
        assert not changed.had_gradient
        assert changed.gradients[0] == pytest.approx(-0.8)


def test_accumulated_gradients_disabled_scaler(tmp_path):
    _fit_with_accumulation(tmp_path, "16-mixed")
    plugin = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", enabled=False))
    with pytest.warns(UserWarning, match="loss scale"):
        resumed = _fit_with_accumulation(tmp_path, plugins=plugin, resume=True)
    assert not resumed.had_gradient


def test_accumulated_gradients_changed_window(tmp_path):
    _fit_with_accumulation(tmp_path)
    with pytest.warns(UserWarning, match="accumulate_grad_batches"):
        resumed = _fit_with_accumulation(tmp_path, factor=4, resume=True)
    assert not resumed.had_gradient


def test_accumulated_gradients_scheduler(tmp_path):
    _fit_with_accumulation(tmp_path, factor=1, callbacks=[GradientAccumulationScheduler({0: 2})])
    with pytest.warns(UserWarning, match="accumulate_grad_batches"):
        resumed = _fit_with_accumulation(
            tmp_path, factor=1, callbacks=[GradientAccumulationScheduler({0: 2})], resume=True
        )
    assert not resumed.had_gradient


def test_accumulated_gradients_single_process_ddp(tmp_path, single_process_pg):
    uninterrupted = _fit_with_accumulation(tmp_path, strategy="ddp")
    resumed = _fit_with_accumulation(tmp_path, strategy="ddp", resume=True)
    assert resumed.gradients == uninterrupted.gradients[1:]
    assert torch.equal(resumed.layer.weight, uninterrupted.layer.weight)


@pytest.mark.parametrize("callback", [OnExceptionCheckpoint, ModelCheckpoint])
def test_accumulated_gradients_incomplete_batch(tmp_path, callback):
    class Model(BoringModel):
        def training_step(self, batch, batch_idx):
            if batch_idx == 3:
                raise RuntimeError("interrupted")
            return super().training_step(batch, batch_idx)

    kwargs = {"save_on_exception": True} if callback is ModelCheckpoint else {}
    trainer = Trainer(
        accelerator="cpu",
        callbacks=[callback(dirpath=tmp_path, filename="error", **kwargs)],
        enable_progress_bar=False,
        max_epochs=1,
        accumulate_grad_batches=2,
        limit_val_batches=0,
        logger=False,
    )
    with pytest.warns(UserWarning, match="incomplete batch"), pytest.raises(RuntimeError, match="interrupted"):
        trainer.fit(Model())
    path = tmp_path / "error.ckpt"
    assert "accumulated_gradients" not in torch.load(path, weights_only=True)
    trainer = Trainer(
        accelerator="cpu", accumulate_grad_batches=2, max_steps=2, logger=False, default_root_dir=tmp_path
    )
    with pytest.warns(UserWarning, match="incomplete batch"):
        trainer.fit(BoringModel(), ckpt_path=path)
