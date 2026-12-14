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
import copy
import logging
import re
import time
from datetime import timedelta
from unittest.mock import patch

import pytest
from torch.utils.data import DataLoader

from lightning.pytorch.callbacks import Callback, OnExceptionCheckpoint
from lightning.pytorch.demos.boring_classes import BoringModel, RandomDataset, RandomIterableDataset
from lightning.pytorch.trainer.trainer import Trainer
from lightning.pytorch.utilities.exceptions import MisconfigurationException
from tests_pytorch.helpers.runif import RunIf


@pytest.mark.parametrize("max_epochs", [1, 2, 3])
@pytest.mark.parametrize("denominator", [1, 3, 4])
def test_val_check_interval(tmp_path, max_epochs, denominator):
    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.train_epoch_calls = 0
            self.val_epoch_calls = 0

        def on_train_epoch_start(self) -> None:
            self.train_epoch_calls += 1

        def on_validation_epoch_start(self) -> None:
            if not self.trainer.sanity_checking:
                self.val_epoch_calls += 1

    model = TestModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        enable_checkpointing=False,
        logger=False,
        max_epochs=max_epochs,
        val_check_interval=1 / denominator,
    )
    trainer.fit(model)

    assert model.train_epoch_calls == max_epochs
    assert model.val_epoch_calls == max_epochs * denominator


@pytest.mark.parametrize("value", [1, 1.0])
def test_val_check_interval_info_message(caplog, value):
    with caplog.at_level(logging.INFO):
        Trainer(val_check_interval=value)
    assert f"`Trainer(val_check_interval={value})` was configured" in caplog.text
    message = "configured so validation will run"
    assert message in caplog.text

    caplog.clear()

    # the message should not appear by default
    with caplog.at_level(logging.INFO):
        Trainer()
    assert message not in caplog.text


@pytest.mark.parametrize("use_infinite_dataset", [True, False])
@pytest.mark.parametrize("accumulate_grad_batches", [1, 2])
def test_validation_check_interval_exceed_data_length_correct(tmp_path, use_infinite_dataset, accumulate_grad_batches):
    data_samples_train = 4
    max_epochs = 3
    max_steps = data_samples_train * max_epochs
    max_opt_steps = max_steps // accumulate_grad_batches

    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.validation_called_at_step = set()

        def validation_step(self, *args):
            self.validation_called_at_step.add(self.trainer.fit_loop.total_batch_idx + 1)
            return super().validation_step(*args)

        def train_dataloader(self):
            train_ds = (
                RandomIterableDataset(32, count=max_steps + 100)
                if use_infinite_dataset
                else RandomDataset(32, length=data_samples_train)
            )
            return DataLoader(train_ds)

    model = TestModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        limit_val_batches=1,
        max_steps=max_opt_steps,
        val_check_interval=3,
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        accumulate_grad_batches=accumulate_grad_batches,
    )

    trainer.fit(model)

    assert trainer.current_epoch == 1 if use_infinite_dataset else max_epochs
    assert trainer.global_step == max_opt_steps
    assert sorted(model.validation_called_at_step) == [3, 6, 9, 12]


def test_validation_check_interval_exceed_data_length_wrong():
    trainer = Trainer(
        limit_train_batches=10,
        val_check_interval=100,
        logger=False,
        enable_checkpointing=False,
    )

    model = BoringModel()
    with pytest.raises(ValueError, match="must be less than or equal to the number of the training batches"):
        trainer.fit(model)


def test_val_check_interval_float_with_none_check_val_every_n_epoch():
    """Test that an exception is raised when `val_check_interval` is set to float with
    `check_val_every_n_epoch=None`"""
    with pytest.raises(
        MisconfigurationException,
        match=re.escape(
            "`val_check_interval` should be an integer or a time-based duration (str 'DD:HH:MM:SS', "
            "datetime.timedelta, or dict kwargs for timedelta) when `check_val_every_n_epoch=None`."
        ),
    ):
        Trainer(
            val_check_interval=0.5,
            check_val_every_n_epoch=None,
        )


@pytest.mark.parametrize("accumulate_grad_batches", [1, 3])
def test_val_check_interval_unit_step(tmp_path, accumulate_grad_batches):
    """Test that `val_check_interval_unit='step'` validates every N optimizer steps, even when the number of batches
    per epoch is not a multiple of `accumulate_grad_batches`."""

    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.validation_called_at_step = []

        def on_validation_start(self):
            self.validation_called_at_step.append(self.trainer.global_step)

    # 7 batches with accumulation 3 leaves a partial window that still steps, so each epoch has 3 optimizer steps
    model = TestModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        limit_train_batches=7,
        limit_val_batches=1,
        max_epochs=4,
        val_check_interval=2,
        val_check_interval_unit="step",
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        accumulate_grad_batches=accumulate_grad_batches,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    assert model.validation_called_at_step == list(range(2, trainer.global_step + 1, 2))


@pytest.mark.parametrize("stop_at_step", [5, 6])
def test_val_check_interval_unit_step_resume(tmp_path, stop_at_step):
    """Test that validation stays on multiples of `val_check_interval` optimizer steps after resuming, whether the
    checkpoint was saved mid-epoch or at the end of an epoch."""

    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.validation_called_at_step = []

        def on_validation_start(self):
            self.validation_called_at_step.append(self.trainer.global_step)

    trainer_kwargs = {
        "default_root_dir": tmp_path,
        "limit_train_batches": 7,
        "limit_val_batches": 1,
        "val_check_interval": 2,
        "val_check_interval_unit": "step",
        "check_val_every_n_epoch": None,
        "num_sanity_val_steps": 0,
        "accumulate_grad_batches": 3,
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    model = TestModel()
    trainer = Trainer(max_steps=stop_at_step, **trainer_kwargs)
    trainer.fit(model)
    ckpt_path = tmp_path / "stopped.ckpt"
    trainer.save_checkpoint(ckpt_path)

    resumed_model = TestModel()
    trainer = Trainer(max_epochs=4, **trainer_kwargs)
    trainer.fit(resumed_model, ckpt_path=ckpt_path)

    validated_at = model.validation_called_at_step + resumed_model.validation_called_at_step
    assert validated_at == list(range(2, trainer.global_step + 1, 2))


def test_val_check_interval_unit_step_manual_optimization_skipped_step(tmp_path):
    """Test that a batch that doesn't step the optimizer doesn't validate again at the same `global_step`."""

    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.validation_called_at_step = []

        def training_step(self, batch, batch_idx):
            opt = self.optimizers()
            loss = self.step(batch)
            self.manual_backward(loss)
            if batch_idx not in (2, 3):
                opt.step()
            opt.zero_grad()

        def on_validation_start(self):
            self.validation_called_at_step.append(self.trainer.global_step)

    model = TestModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        limit_train_batches=10,
        limit_val_batches=1,
        max_epochs=1,
        val_check_interval=2,
        val_check_interval_unit="step",
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    assert trainer.global_step == 8
    assert model.validation_called_at_step == [2, 4, 6, 8]


@pytest.mark.parametrize(
    ("steps_per_batch", "val_check_interval", "expected"),
    [
        # steps 2, 4, ..., 12: 3 is passed on the way to 4, 9 on the way to 10
        (2, 3, [4, 6, 10, 12]),
        # steps 3, 6, ..., 18: every batch passes a multiple of 2
        (3, 2, [3, 6, 9, 12, 15, 18]),
    ],
)
def test_val_check_interval_unit_step_manual_optimization_multiple_steps(
    tmp_path, steps_per_batch, val_check_interval, expected
):
    """Test that a batch taking several optimizer steps validates once it reaches or passes a multiple of
    `val_check_interval`, even when `global_step` never lands exactly on it."""

    class TestModel(BoringModel):
        def __init__(self):
            super().__init__()
            self.automatic_optimization = False
            self.validation_called_at_step = []

        def training_step(self, batch, batch_idx):
            opt = self.optimizers()
            loss = self.step(batch)
            self.manual_backward(loss)
            for _ in range(steps_per_batch):
                opt.step()
            opt.zero_grad()

        def on_validation_start(self):
            self.validation_called_at_step.append(self.trainer.global_step)

    model = TestModel()
    trainer = Trainer(
        default_root_dir=tmp_path,
        limit_train_batches=6,
        limit_val_batches=1,
        max_epochs=1,
        val_check_interval=val_check_interval,
        val_check_interval_unit="step",
        check_val_every_n_epoch=None,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model)

    assert trainer.global_step == 6 * steps_per_batch
    assert model.validation_called_at_step == expected


@pytest.mark.parametrize(
    ("interrupt_at", "save_at_step", "expected_after_resume"),
    [
        # failed in the middle of the validation run after the batch that passed step 3 on its way to 4: that
        # validation is finished on resume
        ("validation_step", 4, [4, 6, 10]),
        # saved after that validation finished: it doesn't run again
        ("on_validation_end", 4, [6, 10]),
        # saved after the first batch, which didn't step: no validation was due at step 0
        ("on_train_batch_end", 0, [4, 6, 10]),
        # saved after the batch that passed step 3, before its validation: like with `val_check_interval_unit="batch"`,
        # resuming from `on_train_batch_end` of a batch that is due for validation fast-forwards that validation
        ("on_train_batch_end", 4, [6, 10]),
    ],
)
def test_val_check_interval_unit_step_manual_optimization_restart(
    tmp_path, interrupt_at, save_at_step, expected_after_resume
):
    """Test that resuming from a checkpoint saved during a batch restores the step-based validation check for that
    batch, also when manual optimization passed a multiple of `val_check_interval` without landing on it."""

    class FailInValidation(Exception):
        pass

    class TestModel(BoringModel):
        def __init__(self, fail_in_validation=False):
            super().__init__()
            self.automatic_optimization = False
            self.fail_in_validation = fail_in_validation
            self.validation_called_at_step = []

        def training_step(self, batch, batch_idx):
            opt = self.optimizers()
            loss = self.step(batch)
            self.manual_backward(loss)
            # no step on the first batch, then two per batch: global_step goes 0, 2, 4, 6, 8, 10
            if self.trainer.fit_loop.total_batch_idx > 0:
                opt.step()
                opt.step()
            opt.zero_grad()

        def validation_step(self, batch, batch_idx):
            if self.fail_in_validation and self.trainer.global_step == save_at_step and batch_idx == 1:
                raise FailInValidation
            return super().validation_step(batch, batch_idx)

        def on_validation_start(self):
            self.validation_called_at_step.append(self.trainer.global_step)

    class SaveOnce(Callback):
        def __init__(self):
            self.saved = False

        def save(self, trainer):
            if not self.saved and trainer.global_step == save_at_step:
                self.saved = True
                trainer.save_checkpoint(tmp_path / "on_exception.ckpt")

        def on_validation_end(self, trainer, *_):
            if interrupt_at == "on_validation_end":
                self.save(trainer)

        def on_train_batch_end(self, trainer, *_):
            if interrupt_at == "on_train_batch_end":
                self.save(trainer)

    trainer_kwargs = {
        "default_root_dir": tmp_path,
        "limit_train_batches": 6,
        "limit_val_batches": 2,
        "max_epochs": 1,
        "val_check_interval": 3,
        "val_check_interval_unit": "step",
        "check_val_every_n_epoch": None,
        "num_sanity_val_steps": 0,
        "logger": False,
        "enable_checkpointing": False,
        "enable_progress_bar": False,
        "enable_model_summary": False,
    }
    model = TestModel()
    trainer = Trainer(**trainer_kwargs)
    trainer.fit(model)
    assert model.validation_called_at_step == [4, 6, 10]
    epoch_loop = trainer.fit_loop.epoch_loop

    if interrupt_at == "validation_step":
        interrupted_trainer = Trainer(
            callbacks=OnExceptionCheckpoint(tmp_path), **{**trainer_kwargs, "enable_checkpointing": True}
        )
        with pytest.raises(FailInValidation):
            interrupted_trainer.fit(TestModel(fail_in_validation=True))
    else:
        Trainer(callbacks=SaveOnce(), **trainer_kwargs).fit(TestModel())

    resumed_model = TestModel()
    resumed_trainer = Trainer(**trainer_kwargs)
    resumed_trainer.fit(resumed_model, ckpt_path=tmp_path / "on_exception.ckpt")
    resumed_epoch_loop = resumed_trainer.fit_loop.epoch_loop

    assert resumed_model.validation_called_at_step == expected_after_resume
    assert resumed_trainer.global_step == trainer.global_step
    assert resumed_epoch_loop._batches_that_stepped == epoch_loop._batches_that_stepped
    expected_val_progress = copy.deepcopy(epoch_loop.val_loop.batch_progress.total)
    if interrupt_at == "validation_step":
        # the validation batch that failed was started but never completed
        expected_val_progress.ready += 1
        expected_val_progress.started += 1
    assert resumed_epoch_loop.val_loop.batch_progress.total == expected_val_progress


@pytest.mark.parametrize(
    ("val_check_interval", "check_val_every_n_epoch"),
    [(2, 1), ("00:00:00:10", None)],
)
def test_val_check_interval_unit_step_requires_int_and_no_epoch_gating(val_check_interval, check_val_every_n_epoch):
    with pytest.raises(MisconfigurationException, match="requires an integer `val_check_interval`"):
        Trainer(
            val_check_interval=val_check_interval,
            val_check_interval_unit="step",
            check_val_every_n_epoch=check_val_every_n_epoch,
        )


def test_val_check_interval_unit_invalid():
    with pytest.raises(MisconfigurationException, match="should be 'batch' or 'step'"):
        Trainer(val_check_interval_unit="epoch")


@pytest.mark.parametrize(
    "interval",
    [
        "00:00:00:02",
        {"seconds": 2},
        timedelta(seconds=2),
    ],
)
def test_time_based_val_check_interval(tmp_path, interval):
    call_count = {"count": 0}

    def fake_time():
        result = call_count["count"]
        call_count["count"] += 2
        return result

    with patch("time.monotonic", side_effect=fake_time):
        trainer = Trainer(
            default_root_dir=tmp_path,
            logger=False,
            enable_checkpointing=False,
            max_epochs=1,
            max_steps=5,  # 5 steps: simulate 10s total wall-clock time
            limit_val_batches=1,
            val_check_interval=interval,  # every 2s
        )
        model = BoringModel()
        trainer.fit(model)

    # Assert 5 validations happened
    val_runs = trainer.fit_loop.epoch_loop.val_loop.batch_progress.total.completed
    # The number of validation runs should be equal to the number of times we called fake_time
    assert val_runs == 5, f"Expected 5 validations, got {val_runs}"


@pytest.mark.parametrize(
    ("check_val_every_n_epoch", "val_check_interval", "epoch_duration", "expected_val_batches", "description"),
    [
        (None, "00:00:00:04", 2, [0, 1, 0, 1, 0], "val_check_interval timer only, no epoch gating"),
        (1, "00:00:00:06", 8, [1, 1, 2, 1, 1], "val_check_interval timer only, no epoch gating"),
        (2, "00:00:00:06", 9, [0, 2, 0, 2, 0], "epoch gating, timer shorter than epoch"),
        (2, "00:00:00:03", 9, [0, 3, 0, 3, 0], "epoch gating, timer much shorter than epoch"),
        (2, "00:00:00:20", 9, [0, 0, 0, 1, 0], "epoch gating, timer longer than epoch"),
    ],
)
def test_time_and_epoch_gated_val_check(
    tmp_path, check_val_every_n_epoch, val_check_interval, epoch_duration, expected_val_batches, description
):
    call_count = {"count": 0}

    # Simulate time in steps (each batch is 1 second, epoch_duration=seconds per epoch)
    def fake_time():
        result = call_count["count"]
        call_count["count"] += 1
        return result

    # Custom model to record when validation happens (on what epoch)
    class TestModel(BoringModel):
        val_batches = []
        val_epoch_calls = 0

        def on_train_batch_end(self, *args, **kwargs):
            if (
                isinstance(self.trainer.check_val_every_n_epoch, int)
                and self.trainer.check_val_every_n_epoch > 1
                and (self.trainer.current_epoch + 1) % self.trainer.check_val_every_n_epoch != 0
            ):
                time.monotonic()

        def on_train_epoch_end(self, *args, **kwargs):
            print(trainer.fit_loop.epoch_loop.val_loop.batch_progress.current.completed)
            self.val_batches.append(trainer.fit_loop.epoch_loop.val_loop.batch_progress.total.completed)

        def on_validation_epoch_start(self) -> None:
            self.val_epoch_calls += 1

    max_epochs = 5
    max_steps = max_epochs * epoch_duration
    limit_train_batches = epoch_duration

    trainer_kwargs = {
        "default_root_dir": tmp_path,
        "logger": False,
        "enable_checkpointing": False,
        "max_epochs": max_epochs,
        "max_steps": max_steps,
        "limit_val_batches": 1,
        "limit_train_batches": limit_train_batches,
        "val_check_interval": val_check_interval,
        "check_val_every_n_epoch": check_val_every_n_epoch,
    }

    with patch("time.monotonic", side_effect=fake_time):
        model = TestModel()
        trainer = Trainer(**trainer_kwargs)
        trainer.fit(model)

    # Validate which epochs validation happened
    assert model.val_batches == expected_val_batches, (
        f"\nFAILED: {description}"
        f"\nExpected validation at batches: {expected_val_batches},"
        f"\nGot: {model.val_batches, model.val_epoch_calls}\n"
    )


@pytest.mark.parametrize("rank_zero_decision", [False, True])
def test_time_based_val_check_follows_rank_zero_decision(tmp_path, rank_zero_decision):
    """Test that the time-based validation decision is broadcast from rank 0 instead of using the local clock, so that
    all ranks run validation on the same batch."""
    trainer = Trainer(
        default_root_dir=tmp_path,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        max_epochs=1,
        limit_train_batches=3,
        limit_val_batches=1,
        val_check_interval=timedelta(seconds=0),
    )
    with patch.object(trainer.strategy, "broadcast", return_value=rank_zero_decision) as mock_broadcast:
        trainer.fit(BoringModel())

    mock_broadcast.assert_any_call(True)
    expected_val_runs = 3 if rank_zero_decision else 0
    assert trainer.fit_loop.epoch_loop.val_loop.batch_progress.total.completed == expected_val_runs


def test_time_based_val_check_broadcasts_on_early_stop_and_last_batch(tmp_path):
    """Test that early-return conditions (`should_stop` and `_DataLoaderIterDataFetcher` `is_last_batch`) still go
    through `strategy.broadcast` when time-based `val_check_interval` is active."""

    class EarlyStopModel(BoringModel):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            self.trainer.should_stop = True

    trainer = Trainer(
        default_root_dir=tmp_path,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        max_epochs=1,
        limit_train_batches=3,
        limit_val_batches=1,
        val_check_interval=timedelta(hours=1),
    )
    with patch.object(trainer.strategy, "broadcast", side_effect=lambda x: x) as mock_broadcast:
        trainer.fit(EarlyStopModel())

    mock_broadcast.assert_called_with(True)
    assert trainer.fit_loop.epoch_loop.val_loop.batch_progress.total.completed == 1

    class IterModel(BoringModel):
        def training_step(self, dataloader_iter):
            batch, _, _ = next(dataloader_iter)
            return super().training_step(batch, 0)

    trainer_iter = Trainer(
        default_root_dir=tmp_path,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        max_epochs=1,
        limit_train_batches=1,
        limit_val_batches=1,
        val_check_interval=timedelta(hours=1),
    )
    with patch.object(trainer_iter.strategy, "broadcast", side_effect=lambda x: x) as mock_broadcast_iter:
        trainer_iter.fit(IterModel())

    mock_broadcast_iter.assert_called_with(True)
    assert trainer_iter.fit_loop.epoch_loop.val_loop.batch_progress.total.completed == 1


class _DivergentRankModel(BoringModel):
    def on_train_batch_end(self, outputs, batch, batch_idx):
        if batch_idx == 0 and self.trainer.is_global_zero:
            # Only rank 0 thinks the time interval has elapsed on batch 0
            self.trainer._last_val_time -= 7200.0
        elif batch_idx == 1 and self.trainer.is_global_zero:
            # Only rank 0 sets `should_stop` before `_should_check_val_fx` on batch 1
            self.trainer.should_stop = True

    def validation_step(self, batch, batch_idx):
        out = super().validation_step(batch, batch_idx)
        self.log("val_loss", out["x"], sync_dist=True)
        return out

    def on_validation_end(self):
        self.trainer.should_stop = bool(self.trainer.strategy.broadcast(self.trainer.should_stop))

    def on_train_end(self):
        assert self.trainer.global_step == 2
        assert self.trainer.fit_loop.epoch_loop.val_loop.batch_progress.total.completed == 2


@RunIf(skip_windows=True)
def test_time_based_val_check_ddp_cpu_rank_divergence(tmp_path):
    """Test multi-process collective participation when ranks diverge in local clock time and `should_stop`."""
    trainer = Trainer(
        default_root_dir=tmp_path,
        accelerator="cpu",
        devices=2,
        strategy="ddp_spawn",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        max_epochs=1,
        limit_train_batches=4,
        limit_val_batches=1,
        num_sanity_val_steps=0,
        val_check_interval=timedelta(hours=1),
    )
    trainer.fit(_DivergentRankModel())
