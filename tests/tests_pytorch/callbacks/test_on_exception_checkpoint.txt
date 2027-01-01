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
import logging
from unittest.mock import Mock, call

import pytest

from lightning.pytorch import Trainer
from lightning.pytorch.callbacks import OnExceptionCheckpoint
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities.exceptions import SIGTERMException


def test_on_exception_logs_and_skips_barrier_for_non_signal_exception(tmp_path, caplog):
    class FailingModel(BoringModel):
        def training_step(self, batch, batch_idx):
            raise RuntimeError("rank 0 boom")

    callback = OnExceptionCheckpoint(tmp_path)
    model = FailingModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        max_steps=1,
        limit_val_batches=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[callback],
    )
    trainer.strategy.barrier = Mock()
    trainer.save_checkpoint = Mock(wraps=trainer.save_checkpoint)

    log_ctx = caplog.at_level(logging.ERROR, logger="lightning.pytorch.callbacks.on_exception_checkpoint")
    with log_ctx, pytest.raises(RuntimeError, match="rank 0 boom"):
        trainer.fit(model)

    assert (tmp_path / "on_exception.ckpt").exists()
    trainer.save_checkpoint.assert_not_called()
    assert call("Trainer.save_checkpoint") not in trainer.strategy.barrier.call_args_list
    assert "RuntimeError" in caplog.text
    assert "rank 0 boom" in caplog.text


@pytest.mark.parametrize("exc", [KeyboardInterrupt("stop"), SIGTERMException()])
def test_on_exception_keeps_save_checkpoint_for_signal_exceptions(tmp_path, caplog, exc):
    callback = OnExceptionCheckpoint(tmp_path)
    trainer = Mock()

    with caplog.at_level(logging.ERROR, logger="lightning.pytorch.callbacks.on_exception_checkpoint"):
        callback.on_exception(trainer, Mock(), exc)

    trainer.save_checkpoint.assert_called_once_with(callback.ckpt_path)
    assert type(exc).__name__ in caplog.text


def test_on_exception_non_signal_skips_save_without_model(tmp_path, caplog):
    callback = OnExceptionCheckpoint(tmp_path)
    trainer = Trainer(
        default_root_dir=tmp_path,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )

    with caplog.at_level(logging.WARNING, logger="lightning.pytorch.callbacks.on_exception_checkpoint"):
        callback.on_exception(trainer, Mock(), ValueError("missing model"))

    assert not (tmp_path / "on_exception.ckpt").exists()
    assert "ValueError" in caplog.text
    assert "no model is attached" in caplog.text


def test_on_exception_backward_compat_without_exception_arg(tmp_path):
    callback = OnExceptionCheckpoint(tmp_path)
    trainer = Mock()

    callback.on_exception(trainer)

    trainer.save_checkpoint.assert_called_once_with(callback.ckpt_path)


def test_on_exception_non_signal_skips_barrier(tmp_path, caplog):
    callback = OnExceptionCheckpoint(tmp_path)
    trainer = Mock()
    trainer.model = object()
    trainer.profiler.profile.return_value.__enter__ = Mock(return_value=None)
    trainer.profiler.profile.return_value.__exit__ = Mock(return_value=False)
    trainer._checkpoint_connector.dump_checkpoint.return_value = {"state": 1}

    exc = RuntimeError("rank 1 failed")
    with caplog.at_level(logging.ERROR, logger="lightning.pytorch.callbacks.on_exception_checkpoint"):
        callback.on_exception(trainer, Mock(), exc)

    trainer._checkpoint_connector.dump_checkpoint.assert_called_once_with()
    trainer.strategy.save_checkpoint.assert_called_once_with({"state": 1}, callback.ckpt_path)
    trainer.strategy.barrier.assert_not_called()
    trainer.save_checkpoint.assert_not_called()
    assert "RuntimeError" in caplog.text
    assert "rank 1 failed" in caplog.text


def test_on_exception_save_failure_does_not_mask_original_exception(tmp_path, caplog):
    callback = OnExceptionCheckpoint(tmp_path)
    trainer = Mock()
    trainer.model = object()
    trainer.profiler.profile.return_value.__enter__ = Mock(return_value=None)
    trainer.profiler.profile.return_value.__exit__ = Mock(return_value=False)
    trainer._checkpoint_connector.dump_checkpoint.side_effect = OSError("disk full")

    with caplog.at_level(logging.ERROR, logger="lightning.pytorch.callbacks.on_exception_checkpoint"):
        callback.on_exception(trainer, Mock(), RuntimeError("original failure"))

    assert "RuntimeError" in caplog.text
    assert "original failure" in caplog.text
    assert "Failed to save on-exception checkpoint" in caplog.text
    assert "disk full" in caplog.text
