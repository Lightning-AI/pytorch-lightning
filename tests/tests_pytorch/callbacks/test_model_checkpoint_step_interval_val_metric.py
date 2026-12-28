import math
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.callbacks import model_checkpoint as checkpoint_module
from lightning.pytorch.utilities.exceptions import MisconfigurationException


class TinyDataset(Dataset):
    def __init__(self, n: int = 4):
        self.x = torch.arange(n, dtype=torch.float32).view(-1, 1)
        self.y = self.x.clone()

    def __len__(self):
        return len(self.x)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


class ValMetricModule(LightningModule):
    def __init__(self, val_scores: list[float]):
        super().__init__()
        self.layer = nn.Linear(1, 1)
        self._val_scores = [float(s) for s in val_scores]

    # LightningModule API (minimal)
    def training_step(self, batch, batch_idx):
        x, y = batch
        y_hat = self.layer(x)
        loss = F.mse_loss(y_hat, y)
        return {"loss": loss}

    def validation_step(self, batch, batch_idx):
        # do nothing per-step; we log at epoch end
        pass

    def on_validation_epoch_end(self):
        # Log a validation metric only at validation epoch end
        # Values increase across epochs; best should be the last epoch
        score = self._val_scores[self.current_epoch]
        # use logger=True so it lands in trainer.callback_metrics
        self.log("auroc", torch.tensor(score, dtype=torch.float32), prog_bar=False, logger=True)

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


@pytest.mark.parametrize("val_scores", [[0.1, 0.5, 1.0]])
def test_model_checkpoint_every_n_train_steps_with_val_metric_saves_after_val(tmp_path, val_scores):
    """Reproduces #20919: Using every_n_train_steps with a validation-only metric should save the best checkpoint only
    after the metric is computed at validation, not earlier at the train-step boundary.

    Expectation: best_model_score equals the last (max) val score.

    """
    seed_everything(123)

    # 2 train batches per epoch (so checkpoint triggers at the epoch boundary)
    ds = TinyDataset(n=4)
    train_loader = DataLoader(ds, batch_size=2, shuffle=False)
    val_loader = DataLoader(ds, batch_size=2, shuffle=False)

    model = ValMetricModule(val_scores=val_scores)

    ckpt = ModelCheckpoint(
        dirpath=tmp_path,
        monitor="auroc",
        mode="max",
        save_top_k=1,
        # critical: trigger on train steps, not on epoch end
        every_n_train_steps=2,  # equal to number of train batches per epoch
        train_time_interval=None,
        every_n_epochs=0,
        save_on_train_epoch_end=False,
        save_weights_only=True,
    )

    trainer = Trainer(
        max_epochs=len(val_scores),
        accelerator="cpu",
        devices=1,
        callbacks=[ckpt],
        num_sanity_val_steps=0,
        log_every_n_steps=1,
        limit_train_batches=2,
        limit_val_batches=1,
        enable_checkpointing=True,
        enable_model_summary=False,
        logger=False,
    )

    trainer.fit(model, train_dataloaders=train_loader, val_dataloaders=val_loader)

    assert ckpt.best_model_score is not None
    # Should equal the last (max) validation score
    expected = max(val_scores)
    actual = float(ckpt.best_model_score)
    assert math.isclose(actual, expected, rel_tol=0, abs_tol=1e-6), (
        f"best_model_score should be {expected} (last/maximum val score), got {actual}.\n"
        f"This indicates the checkpoint was saved before the validation metric was computed."
    )


class StepScoreModule(LightningModule):
    """Logs a validation-only metric equal to the global step at which validation runs."""

    def __init__(self):
        super().__init__()
        self.layer = nn.Linear(1, 1)

    def training_step(self, batch, batch_idx):
        x, y = batch
        return F.mse_loss(self.layer(x), y)

    def validation_step(self, batch, batch_idx):
        pass

    def on_validation_epoch_end(self):
        self.log("score", float(self.global_step))

    def configure_optimizers(self):
        return torch.optim.SGD(self.parameters(), lr=0.01)


@pytest.mark.parametrize(
    ("n", "trainer_kwargs"),
    [
        # validation once per epoch (the defaults), so `save_on_train_epoch_end` resolves to True
        (4, {"max_epochs": 3}),
        # iteration-based validation, mid-epoch (#20185)
        (16, {"max_steps": 8, "check_val_every_n_epoch": None, "val_check_interval": 2}),
        # validation twice per epoch
        (8, {"max_epochs": 2, "val_check_interval": 0.5}),
    ],
)
def test_step_checkpoint_scored_with_validation_that_follows_it(tmp_path, n, trainer_kwargs):
    """Test that a step checkpoint saved right before validation is ranked with the metric of that validation, not with
    the one of the previous validation."""
    loader = DataLoader(TinyDataset(n=n), batch_size=2)
    ckpt = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}",
        auto_insert_metric_name=False,
        monitor="score",
        mode="max",
        save_top_k=-1,
        every_n_train_steps=2,
    )
    trainer = Trainer(
        callbacks=[ckpt],
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        **trainer_kwargs,
    )
    trainer.fit(StepScoreModule(), train_dataloaders=loader, val_dataloaders=loader)

    scores = {int(Path(path).stem): float(score) for path, score in ckpt.best_k_models.items()}
    assert scores == {step: float(step) for step in range(2, trainer.global_step + 1, 2)}
    assert ckpt.best_model_path == str(tmp_path / f"{trainer.global_step}.ckpt")


@pytest.mark.parametrize("save_on_train_epoch_end", [None, True])
def test_step_checkpoint_with_train_epoch_metric(tmp_path, save_on_train_epoch_end):
    """Test that monitoring a train epoch metric with `every_n_train_steps` doesn't fail when validation runs before
    the metric is logged at the end of the first epoch."""

    class TrainEpochMetricModule(StepScoreModule):
        def training_step(self, batch, batch_idx):
            loss = super().training_step(batch, batch_idx)
            self.log("train_loss", loss, on_step=False, on_epoch=True)
            return loss

    loader = DataLoader(TinyDataset(n=4), batch_size=2)
    ckpt = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}",
        auto_insert_metric_name=False,
        monitor="train_loss",
        save_top_k=-1,
        every_n_train_steps=2,
        save_on_train_epoch_end=save_on_train_epoch_end,
    )
    trainer = Trainer(
        max_epochs=3,
        callbacks=[ckpt],
        num_sanity_val_steps=0,
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(TrainEpochMetricModule(), train_dataloaders=loader, val_dataloaders=loader)

    assert str(tmp_path / f"{trainer.global_step}.ckpt") in ckpt.best_k_models


def test_deferred_step_checkpoint_consumed_when_train_epoch_metric_is_logged(tmp_path):
    class TrainEpochScore(StepScoreModule):
        def on_train_epoch_end(self):
            self.log("train_score", float(self.global_step))

    loader = DataLoader(TinyDataset(5))
    ckpt = ModelCheckpoint(
        dirpath=tmp_path, filename="{step}", monitor="train_score", save_top_k=-1, every_n_train_steps=3
    )
    trainer = Trainer(accelerator="cpu", max_epochs=2, callbacks=[ckpt], logger=False, num_sanity_val_steps=0)
    trainer.fit(TrainEpochScore(), train_dataloaders=loader, val_dataloaders=loader)

    assert {Path(p).stem for p in ckpt.best_k_models} == {"step=5", "step=6", "step=9"}


@pytest.mark.parametrize("validation_frequency", [1, 2])
def test_step_checkpoint_with_empty_validation_loader(tmp_path, validation_frequency):
    class TrainStepScore(StepScoreModule):
        def training_step(self, batch, batch_idx):
            self.log("train_score", float(self.global_step))
            return super().training_step(batch, batch_idx)

    ckpt = ModelCheckpoint(
        dirpath=tmp_path, filename="{step}", monitor="train_score", save_top_k=-1, every_n_train_steps=2
    )
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=validation_frequency,
        check_val_every_n_epoch=validation_frequency,
        callbacks=[ckpt],
        logger=False,
        num_sanity_val_steps=0,
    )
    trainer.fit(
        TrainStepScore(), train_dataloaders=DataLoader(TinyDataset(2)), val_dataloaders=DataLoader(TinyDataset(0))
    )

    assert {Path(p).stem for p in ckpt.best_k_models} == {
        f"step={2 * epoch}" for epoch in range(1, validation_frequency + 1)
    }


@pytest.mark.parametrize(
    ("checkpoint_interval", "save_last"),
    [
        ({"every_n_train_steps": 4}, True),
        ({"train_time_interval": timedelta(0)}, "link"),
    ],
)
def test_step_checkpoint_does_not_rank_with_previous_validation(tmp_path, checkpoint_interval, save_last):
    class WeightDependentLoss(LightningModule):
        def __init__(self):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(()))
            self.recovery_step = None

        def training_step(self, batch, batch_idx):
            return (self.weight - batch).square().mean()

        def validation_step(self, batch, batch_idx):
            self.log("val_loss", (self.weight - batch).square().mean())

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if self.global_step == 20:
                self.recovery_step = torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"]

        def configure_optimizers(self):
            return torch.optim.SGD(self.parameters(), lr=0.1)

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}-{val_loss:.8f}",
        monitor="val_loss",
        save_top_k=2,
        save_last=save_last,
        **checkpoint_interval,
    )
    model = WeightDependentLoss()
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=4,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    trainer.fit(model, DataLoader(torch.tensor([1.0] * 5 + [0.0] * 3)), DataLoader(torch.tensor([0.4])))

    ranked = {
        torch.load(path, weights_only=True)["global_step"]: (path, score)
        for path, score in checkpoint.best_k_models.items()
    }
    assert set(ranked) == {16, 24}
    for step, (path, score) in ranked.items():
        saved = torch.load(path, weights_only=True)
        loss = (saved["state_dict"]["weight"] - 0.4).square()
        torch.testing.assert_close(score, loss)
        assert Path(path).name == f"step={step}-val_loss={loss:.8f}.ckpt"
    assert model.recovery_step == (20 if save_last is True else 16)
    assert (tmp_path / "last.ckpt").is_symlink() == (save_last == "link")


@pytest.mark.parametrize(
    ("checkpoint_kwargs", "expected_scores"),
    [
        ({"monitor": "train_score", "every_n_train_steps": 2}, {2: 1, 4: 3, 6: 5, 8: 7}),
        ({"monitor": "score", "every_n_train_steps": 2}, {2: 1, 4: 4, 6: 5, 8: 8}),
        ({"monitor": None, "every_n_train_steps": 2, "save_top_k": -1}, {}),
        ({"monitor": "val_score", "every_n_train_steps": 2, "save_top_k": -1}, {4: 4, 6: 4, 8: 8}),
        ({"monitor": "val_score", "every_n_train_steps": 4}, {4: 4, 8: 8}),
        ({"monitor": "val_score", "every_n_epochs": 1, "save_on_train_epoch_end": True}, {8: 8}),
    ],
)
def test_validation_metric_freshness_preserves_checkpoint_schedules(tmp_path, checkpoint_kwargs, expected_scores):
    class TrainAndValidationScore(StepScoreModule):
        def training_step(self, batch, batch_idx):
            self.log("train_score", float(self.global_step))
            self.log("score", float(self.global_step))
            return super().training_step(batch, batch_idx)

        def on_validation_epoch_end(self):
            super().on_validation_epoch_end()
            self.log("val_score", float(self.global_step))

    checkpoint = ModelCheckpoint(dirpath=tmp_path, filename="{step}", **({"save_top_k": 10} | checkpoint_kwargs))
    loader = DataLoader(TinyDataset(8))
    Trainer(
        accelerator="cpu",
        max_epochs=1,
        val_check_interval=4,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(TrainAndValidationScore(), loader, loader)

    expected_steps = expected_scores.keys() if expected_scores else (2, 4, 6, 8)
    assert {path.name for path in tmp_path.glob("*.ckpt")} == {f"step={step}.ckpt" for step in expected_steps}
    assert {Path(path).stem: float(score) for path, score in checkpoint.best_k_models.items()} == {
        f"step={step}": score for step, score in expected_scores.items()
    }


def test_step_checkpoint_with_external_replacement_of_validation_metric(tmp_path):
    class ReplacedScore(StepScoreModule):
        def on_train_batch_start(self, batch, batch_idx):
            if self.global_step == 5:
                self.trainer.callback_metrics["score"] = torch.tensor(60.0)

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path, filename="{step}", monitor="score", save_top_k=3, every_n_train_steps=2
    )
    loader = DataLoader(TinyDataset(8))
    Trainer(
        accelerator="cpu",
        max_epochs=1,
        val_check_interval=4,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(ReplacedScore(), loader, loader)
    assert checkpoint.best_k_models[str(tmp_path / "step=6.ckpt")].item() == 60


@pytest.mark.parametrize("save_interval", [3, 5])
def test_step_checkpoint_defers_stale_scores_across_validation_intervals(tmp_path, save_interval):
    class RecordSaves(StepScoreModule):
        def __init__(self):
            super().__init__()
            self.saved_steps = []

        def on_save_checkpoint(self, checkpoint):
            self.saved_steps.append(checkpoint["global_step"])

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}-{score:.0f}",
        monitor="score",
        mode="max",
        save_top_k=2,
        every_n_train_steps=save_interval,
    )
    loader = DataLoader(TinyDataset(8))
    model = RecordSaves()
    Trainer(
        accelerator="cpu",
        max_epochs=4,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(model, loader, loader)

    files = sorted(path.name for path in tmp_path.glob("*.ckpt"))
    assert files == ["step=24-score=24.ckpt", "step=32-score=32.ckpt"]
    assert model.saved_steps == [8, 16, 24, 32]
    assert [torch.load(tmp_path / path, weights_only=True)["global_step"] for path in files] == [24, 32]


@pytest.mark.parametrize("last_name", ["last", "{step}-last"])
def test_time_checkpoint_defers_ranking_and_keeps_last_link_readable(tmp_path, last_name, monkeypatch):
    clock = 0
    trigger_steps = (9, 12, 19, 21, 28, 30)
    monkeypatch.setattr(checkpoint_module, "time", SimpleNamespace(monotonic=lambda: clock))

    class ReadRecoveryCheckpoint(StepScoreModule):
        def __init__(self):
            super().__init__()
            self.recovery_steps = []

        def training_step(self, batch, batch_idx):
            nonlocal clock
            if self.global_step + 1 in trigger_steps:
                clock += 1
            return super().training_step(batch, batch_idx)

        def on_train_batch_end(self, outputs, batch, batch_idx):
            if self.global_step in trigger_steps:
                self.recovery_steps.append(torch.load(checkpoint.last_model_path, weights_only=True)["global_step"])

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}",
        monitor="score",
        mode="max",
        save_top_k=2,
        train_time_interval=timedelta(seconds=1),
        save_last="link",
        save_on_train_epoch_end=True,
    )
    checkpoint.CHECKPOINT_NAME_LAST = last_name
    loader = DataLoader(TinyDataset(8))
    model = ReadRecoveryCheckpoint()
    Trainer(
        accelerator="cpu",
        max_steps=31,
        val_check_interval=8,
        check_val_every_n_epoch=None,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(model, DataLoader(TinyDataset(6)), loader)

    assert model.recovery_steps == [9, 12, 16, 16, 24, 24]
    assert list(checkpoint.best_k_models) == [str(tmp_path / "step=16.ckpt"), str(tmp_path / "step=24.ckpt")]
    assert Path(checkpoint.last_model_path).resolve() == tmp_path / "step=24.ckpt"


def test_step_checkpoint_deferral_keeps_last_save_schedule(tmp_path):
    class ReadLastAfterValidation(StepScoreModule):
        def __init__(self):
            super().__init__()
            self.last_after_validation = None

        def on_validation_end(self):
            if self.global_step == 16:
                self.last_after_validation = torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"]

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}",
        monitor="score",
        mode="max",
        save_top_k=2,
        every_n_train_steps=3,
        save_last=True,
    )
    loader = DataLoader(TinyDataset(8))
    model = ReadLastAfterValidation()
    Trainer(
        accelerator="cpu",
        max_steps=19,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(model, loader, loader)

    assert {Path(path).stem for path in checkpoint.best_k_models} == {"step=8", "step=16"}
    assert model.last_after_validation == 15
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"] == 18


def test_deferred_ranking_can_follow_last_save_at_same_global_step(tmp_path):
    checkpoint = ModelCheckpoint(
        dirpath=tmp_path,
        filename="{step}",
        monitor="score",
        mode="max",
        save_top_k=3,
        every_n_train_steps=1,
        save_last=True,
    )
    loader = DataLoader(TinyDataset(16))
    Trainer(
        accelerator="cpu",
        max_epochs=1,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        val_check_interval=5,
        accumulate_grad_batches=2,
    ).fit(StepScoreModule(), loader, loader)

    assert {Path(path).stem for path in checkpoint.best_k_models} == {"step=2", "step=5", "step=7"}
    assert torch.load(tmp_path / "last.ckpt", weights_only=True)["global_step"] == 8


def test_step_checkpoint_does_not_rank_when_validation_leaves_metric_unchanged(tmp_path):
    class IntermittentValidationScore(StepScoreModule):
        def on_validation_epoch_end(self):
            if self.global_step != 10:
                super().on_validation_epoch_end()

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path, filename="{step}", monitor="score", save_top_k=2, every_n_train_steps=8
    )
    loader = DataLoader(TinyDataset(15))
    Trainer(
        accelerator="cpu",
        max_epochs=1,
        val_check_interval=5,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    ).fit(IntermittentValidationScore(), loader, loader)

    assert list(checkpoint.best_k_models) == [str(tmp_path / "step=15.ckpt")]


def test_step_checkpoint_still_rejects_missing_monitor(tmp_path):
    checkpoint = ModelCheckpoint(dirpath=tmp_path, monitor="missing", every_n_train_steps=2)
    loader = DataLoader(TinyDataset(4))
    trainer = Trainer(
        accelerator="cpu",
        max_epochs=1,
        val_check_interval=2,
        callbacks=[checkpoint],
        logger=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    with pytest.raises(MisconfigurationException, match="could not find the monitored key"):
        trainer.fit(StepScoreModule(), loader, loader)


@pytest.mark.parametrize(
    ("interval", "trainer_kwargs", "final_step"),
    [
        (20, {"max_epochs": 3, "check_val_every_n_epoch": 2}, 24),
        (10, {"max_steps": 10}, 10),
        (10, {"max_steps": 10, "val_check_interval": 4}, 10),
    ],
)
def test_unranked_checkpoint_at_train_end(tmp_path, interval, trainer_kwargs, final_step, recwarn):
    class TestableModel(StepScoreModule):
        def test_step(self, batch, batch_idx):
            self.log("weight", self.layer.weight.squeeze())

    checkpoint = ModelCheckpoint(
        dirpath=tmp_path, filename="{step}-{score:.0f}", monitor="score", every_n_train_steps=interval
    )
    loader = DataLoader(TinyDataset(8))
    model = TestableModel()
    trainer = Trainer(accelerator="cpu", callbacks=[checkpoint], logger=False, **trainer_kwargs)
    trainer.fit(model, loader, loader)
    assert list(tmp_path.glob("*.ckpt")) == [Path(checkpoint.best_model_path)]
    assert sum("not validated" in str(w.message) for w in recwarn) == 1
    assert checkpoint.best_model_score is None
    assert checkpoint.best_k_models == {}
    saved = torch.load(checkpoint.best_model_path, weights_only=True)
    assert saved["global_step"] == final_step
    assert "score=16" not in checkpoint.best_model_path
    assert "score=8" not in checkpoint.best_model_path
    assert saved["callbacks"][checkpoint.state_key]["best_model_path"] == checkpoint.best_model_path
    torch.testing.assert_close(saved["state_dict"], model.state_dict())
    expected = model.layer.weight.item()
    with torch.no_grad():
        model.layer.weight.zero_()
    assert trainer.test(dataloaders=loader, ckpt_path="best")[0]["weight"] == pytest.approx(expected)


@pytest.mark.parametrize("save_last", [True, "link"])
def test_unranked_checkpoint_is_separate_from_last_and_resumes(tmp_path, save_last):
    class ManualModel(StepScoreModule):
        automatic_optimization = False

        def training_step(self, batch, batch_idx):
            optimizer = self.optimizers()
            optimizer.zero_grad()
            self.manual_backward(super().training_step(batch, batch_idx))
            self.saved_models = {batch_idx: {k: v.clone() for k, v in self.state_dict().items()}}
            optimizer.step()

    loader = DataLoader(TinyDataset(8))
    kwargs = {"dirpath": tmp_path, "monitor": "score", "every_n_train_steps": 10, "save_last": save_last}
    checkpoint = ModelCheckpoint(**kwargs)
    model = ManualModel()
    trainer = Trainer(accelerator="cpu", max_steps=10, callbacks=[checkpoint], logger=False)
    with pytest.warns(UserWarning, match="not validated"):
        trainer.fit(model, loader, loader)

    assert checkpoint.best_model_path != checkpoint.last_model_path
    assert Path(checkpoint.last_model_path).is_file()
    saved = torch.load(checkpoint.best_model_path, weights_only=True)
    torch.testing.assert_close(saved["state_dict"], model.state_dict())
    assert saved["callbacks"][checkpoint.state_key]["best_model_path"] == checkpoint.best_model_path

    resumed = ModelCheckpoint(**kwargs)
    trainer = Trainer(accelerator="cpu", max_steps=11, callbacks=[resumed], logger=False)
    trainer.fit(ManualModel(), loader, loader, ckpt_path=checkpoint.best_model_path)
    assert trainer.global_step == 11
    assert resumed.best_model_path == checkpoint.best_model_path
    assert resumed.best_model_score is None
    assert not resumed.best_k_models


@pytest.mark.parametrize("resume_from_exception", [False, True])
def test_unranked_checkpoint_preserves_last_after_continuing_fit(tmp_path, resume_from_exception):
    class FailingModel(StepScoreModule):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if self.global_step == 11:
                raise RuntimeError("interrupted")

    loader = DataLoader(TinyDataset(8))
    kwargs = {
        "dirpath": tmp_path,
        "filename": "{step}",
        "monitor": "score",
        "every_n_train_steps": 10,
        "save_last": True,
        "save_on_exception": resume_from_exception,
    }
    checkpoint = ModelCheckpoint(**kwargs)
    trainer = Trainer(
        accelerator="cpu", max_steps=11 if resume_from_exception else 10, callbacks=[checkpoint], logger=False
    )
    model = StepScoreModule()
    if resume_from_exception:
        with pytest.raises(RuntimeError, match="interrupted"):
            trainer.fit(FailingModel(), loader, loader)
        checkpoint = ModelCheckpoint(**kwargs)
        trainer = Trainer(accelerator="cpu", max_steps=22, callbacks=[checkpoint], logger=False)
        trainer.fit(model, loader, loader, ckpt_path=tmp_path / "step=11.ckpt")
    else:
        trainer.fit(model, loader, loader)
        trainer.fit_loop.epoch_loop.max_steps = 22
        trainer.fit(model, loader, loader)

    assert Path(checkpoint.last_model_path) == tmp_path / "last.ckpt"
    assert Path(checkpoint.last_model_path).is_file()
    assert torch.load(checkpoint.last_model_path, weights_only=True)["global_step"] == 20
    assert torch.load(checkpoint.best_model_path, weights_only=True)["global_step"] == 22


def test_unranked_checkpoint_only_on_normal_train_end(tmp_path, recwarn):
    class FailingModel(StepScoreModule):
        def on_train_batch_end(self, outputs, batch, batch_idx):
            if self.global_step == 10:
                raise RuntimeError("interrupted")

    checkpoint = ModelCheckpoint(dirpath=tmp_path, monitor="score", every_n_train_steps=10)
    loader = DataLoader(TinyDataset(8))
    trainer = Trainer(accelerator="cpu", max_steps=11, callbacks=[checkpoint], logger=False)
    with pytest.raises(RuntimeError, match="interrupted"):
        trainer.fit(FailingModel(), loader, loader)
    assert not checkpoint.best_model_path
    assert not list(tmp_path.glob("*.ckpt"))
    assert not any("not validated" in str(w.message) for w in recwarn)
