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
from lightning.pytorch.callbacks import BatchSizeFinder, Callback, LearningRateFinder, ModelCheckpoint
from lightning.pytorch.demos.boring_classes import BoringModel, RandomDataset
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


def test_hpc_ckpt_version_ignores_unrelated_files(tmp_path):
    """Test that files in the root dir that don't follow the ``hpc_ckpt_{version}.ckpt`` scheme are ignored."""
    connector = Trainer(default_root_dir=tmp_path)._checkpoint_connector
    for name in ("model_ckpt_best.pt", "my_ckpt_100.ckpt", "ckpt_7.ckpt", "hpc_ckpt_best.ckpt", "hpc_ckpt_4.ckpt.tmp9"):
        (tmp_path / name).touch()

    assert connector._CheckpointConnector__max_ckpt_version_in_folder(tmp_path) is None
    assert connector.hpc_save_path(tmp_path) == os.path.join(tmp_path, "hpc_ckpt_1.ckpt")
    assert connector._hpc_resume_path is None

    (tmp_path / "hpc_ckpt_2.ckpt").touch()
    assert connector.hpc_save_path(tmp_path) == os.path.join(tmp_path, "hpc_ckpt_3.ckpt")
    assert connector._hpc_resume_path == str(tmp_path / "hpc_ckpt_2.ckpt")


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


def _make_checkpoint_dir(path, files, mtime):
    path.mkdir()
    for name in files:
        (path / name).touch()
        os.utime(path / name, (mtime, mtime))
    os.utime(path, (mtime, mtime))


def test_ckpt_path_last_falls_back_from_incomplete_sharded_checkpoint(tmp_path):
    """A sharded last checkpoint whose save did not finish is skipped in favor of the newest complete checkpoint."""
    complete = ["meta.pt", ".metadata", "__0_0.distcp"]
    _make_checkpoint_dir(tmp_path / "epoch=0-step=2.ckpt", complete, mtime=1000)
    _make_checkpoint_dir(tmp_path / "epoch=0-step=4.ckpt", complete, mtime=2000)
    # a top-k checkpoint whose save did not finish either
    _make_checkpoint_dir(tmp_path / "epoch=0-step=6.ckpt", [".metadata", "__0_0.distcp"], mtime=3000)
    _make_checkpoint_dir(tmp_path / "last.ckpt", [".metadata", "__0_0.distcp"], mtime=3000)
    trainer = Trainer(default_root_dir=tmp_path, callbacks=ModelCheckpoint(dirpath=tmp_path), logger=False)
    connector = trainer._checkpoint_connector

    with pytest.warns(UserWarning, match=r"last\.ckpt' is incomplete.*epoch=0-step=4\.ckpt' instead"):
        ckpt_path = connector._parse_ckpt_path(TrainerFn.FITTING, "last", model_provided=True, model_connected=True)
    assert ckpt_path == str(tmp_path / "epoch=0-step=4.ckpt")

    # the time of a sharded checkpoint is the time its metadata file was written
    os.utime(tmp_path / "epoch=0-step=2.ckpt" / "meta.pt", (2500, 2500))
    with pytest.warns(UserWarning, match="incomplete"):
        ckpt_path = connector._parse_ckpt_path(TrainerFn.FITTING, "last", model_provided=True, model_connected=True)
    assert ckpt_path == str(tmp_path / "epoch=0-step=2.ckpt")


def test_ckpt_path_last_incomplete_sharded_checkpoint_without_fallback(tmp_path):
    """Without a complete checkpoint to fall back to, an incomplete last checkpoint raises an error."""
    _make_checkpoint_dir(tmp_path / "last.ckpt", [], mtime=1000)
    trainer = Trainer(default_root_dir=tmp_path, callbacks=ModelCheckpoint(dirpath=tmp_path), logger=False)
    with pytest.raises(ValueError, match=r"last\.ckpt' is incomplete.*no complete checkpoint was found"):
        trainer._checkpoint_connector._parse_ckpt_path(
            TrainerFn.FITTING, "last", model_provided=True, model_connected=True
        )


@pytest.mark.parametrize("last_files", [["meta.pt", ".metadata", "__0_0.distcp"], ["latest", "zero_to_fp32.py"]])
def test_ckpt_path_last_complete_directory_is_kept(tmp_path, last_files):
    """A complete sharded last checkpoint, and directories of other formats (e.g. DeepSpeed), are used as before."""
    _make_checkpoint_dir(tmp_path / "epoch=0-step=4.ckpt", ["meta.pt", ".metadata"], mtime=1000)
    _make_checkpoint_dir(tmp_path / "last.ckpt", last_files, mtime=2000)
    trainer = Trainer(default_root_dir=tmp_path, callbacks=ModelCheckpoint(dirpath=tmp_path), logger=False)
    ckpt_path = trainer._checkpoint_connector._parse_ckpt_path(
        TrainerFn.FITTING, "last", model_provided=True, model_connected=True
    )
    assert ckpt_path == str(tmp_path / "last.ckpt")
