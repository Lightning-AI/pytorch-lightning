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
"""
On exception checkpointing
==========================

Automatically save a checkpoints on exception.
"""

import os
import weakref
from typing import Any, Optional

from typing_extensions import override

import lightning.pytorch as pl
from lightning.fabric.utilities.types import _PATH
from lightning.pytorch.callbacks import Checkpoint


class OnExceptionCheckpoint(Checkpoint):
    """Used to save a checkpoint on exception.

    Args:
        dirpath: directory to save the checkpoint file.
        filename: checkpoint filename. This must not include the extension.

    Raises:
        ValueError:
            If ``filename`` is empty.


    Example:
        >>> from lightning.pytorch import Trainer
        >>> from lightning.pytorch.callbacks import OnExceptionCheckpoint
        >>> trainer = Trainer(callbacks=[OnExceptionCheckpoint(".")])

    """

    FILE_EXTENSION = ".ckpt"

    def __init__(self, dirpath: _PATH, filename: str = "on_exception") -> None:
        super().__init__()
        if not filename:
            raise ValueError("The filename cannot be empty")
        # not optional because an exception could occur at any moment, so we cannot wait until the `setup` hook
        self.dirpath = dirpath
        self.filename = filename
        # the `Trainer` instance that reached `on_train_start` in the current run, if any
        self._trained_trainer: Optional[weakref.ref] = None
        # the `LightningModule` that reached `on_train_start` in the current run, if any
        self._trained_module: Optional[weakref.ref] = None
        # the trainer's per-run token recorded at `on_train_start`, if any. `Trainer`
        # increments `_run_token` on every `fit()` / `validate()` / `test()` /
        # `predict()` entry, so a mismatch means the exception belongs to a later
        # entry than the run that trained.
        self._trained_run_token: Optional[int] = None

    @property
    def ckpt_path(self) -> str:
        return os.path.join(self.dirpath, self.filename + self.FILE_EXTENSION)

    @override
    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        # the recorded trainer and module are per-run state: a `weakref` cannot be pickled (for
        # example when the trainer is sent to spawned processes), and a deserialized callback
        # belongs to a new run in which training has not started yet
        state["_trained_trainer"] = None
        state["_trained_module"] = None
        state["_trained_run_token"] = None
        return state

    @override
    def setup(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        # Reset at the start of every run: callback `teardown` hooks do not run on the exception
        # path, so if an earlier callback raises inside `on_exception`, the recorded trainer and
        # module would otherwise stay set from the previous run.
        self._trained_trainer = None
        self._trained_module = None
        self._trained_run_token = None

    @override
    def on_train_start(
        self, trainer: "pl.Trainer", pl_module: Optional["pl.LightningModule"] = None, *_: Any, **__: Any
    ) -> None:
        self._trained_trainer = weakref.ref(trainer)
        self._trained_module = weakref.ref(pl_module) if pl_module is not None else None
        self._trained_run_token = trainer._run_token

    @override
    def on_exception(
        self, trainer: "pl.Trainer", pl_module: Optional["pl.LightningModule"] = None, *_: Any, **__: Any
    ) -> None:
        # Imported here to avoid a circular import: `trainer.states` pulls in the
        # `trainer` package while `callbacks` is still initializing.
        from lightning.pytorch.trainer.states import TrainerFn

        if not isinstance(trainer.state.fn, TrainerFn) or trainer.state.fn is not TrainerFn.FITTING:
            # The exception did not interrupt a training run: `validate()`, `test()` and
            # `predict()` set `state.fn` to their own function and do not clear the
            # previous run's training loader, so without this check a `MisconfigurationException`
            # raised before `attach_data()` (for example passing both `dataloaders` and
            # `datamodule`) would be mistaken for a training failure and overwrite the
            # resumable checkpoint with the previous run's stale step counter.
            return
        if self._trained_run_token is None or self._trained_run_token != trainer._run_token:
            # The exception belongs to a later `fit()` / `validate()` / `test()` /
            # `predict()` entry than the run that reached `on_train_start`. For example,
            # a retry on the same `Trainer` whose `datamodule.setup()` or an earlier
            # callback's `setup()` reads `trainer.estimated_stepping_batches` — which
            # calls `fit_loop.setup_data()` and repopulates the training loader — and
            # then raises before this callback's `setup()` runs: the trainer and module
            # identities still match and the loader is populated again, but training
            # never started in this entry, so the state on disk would be overwritten
            # with the previous run's un-restored state.
            return
        if self._trained_trainer is None or self._trained_trainer() is not trainer:
            # The exception occurred before training started in this run, for example in
            # `prepare_data()`, `setup()` or another hook that runs before the checkpoint is
            # restored. The trainer still holds the un-restored initial state (global step 0), and
            # saving it would overwrite a resumable checkpoint: `ckpt_path="last"` would then pick
            # this file and silently restart from step 0. Binding the check to the `Trainer`
            # instance also covers a retry that fails before this callback's `setup()` hook runs,
            # where a plain flag would still be set from the previous run.
            return
        if self._trained_module is not None and self._trained_module() is not pl_module:
            # The exception occurred in a `fit()` call that never started training with the module
            # recorded at `on_train_start`. For example, a retry that reuses the same `Trainer`
            # after an earlier callback raised inside `on_exception` and is passed both
            # `train_dataloaders` and `datamodule`: `_fit_impl` rejects the arguments before
            # `attach_data()` clears the previous loader, so the trainer identity still matches
            # and `train_dataloader` is still set — but the module attached to the trainer is the
            # new, untrained one. Saving it would overwrite the resumable checkpoint with the
            # stale step counter and the new model's weights. The module check only applies when
            # a module was recorded at `on_train_start`; when `on_train_start` was invoked
            # without one, the trainer and dataloader checks above still apply.
            return
        if trainer.train_dataloader is None:
            # The exception occurred before the current `fit()` call set up its training data.
            # Attaching the data at the start of every `fit()` call resets the fit loop's
            # combined loader, and it is only rebuilt by `FitLoop.setup_data()`, which runs
            # before `on_train_start`. The trainer identity check above cannot rule this case
            # out on its own: on a retry that reuses the same `Trainer` and fails in
            # `prepare_data()` — which runs before the `setup()` hooks — the recorded trainer
            # still matches if it stayed set from the previous call, which happens when an
            # earlier callback raised inside its `on_exception` and this callback never got to
            # handle that exception and clear the record.
            return
        self._trained_trainer = None
        self._trained_module = None
        self._trained_run_token = None
        # overwrite if necessary
        trainer.save_checkpoint(self.ckpt_path)

    @override
    def teardown(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        self._trained_trainer = None
        self._trained_module = None
        self._trained_run_token = None
        trainer.strategy.remove_checkpoint(self.ckpt_path)
