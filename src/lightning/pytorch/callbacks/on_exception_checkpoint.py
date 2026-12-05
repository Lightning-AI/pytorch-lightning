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
from typing import Any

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
        self._training_started = False

    @property
    def ckpt_path(self) -> str:
        return os.path.join(self.dirpath, self.filename + self.FILE_EXTENSION)

    @override
    def setup(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        # Reset at the start of every run: callback `teardown` hooks do not run on the exception
        # path, so if an earlier callback raises inside `on_exception`, this flag would otherwise
        # stay set from the previous run. `setup` runs at the start of every `fit()` before
        # `LightningModule.setup` can fail, so the flag always reflects training started in the
        # current run, even when the callback is reused across retries.
        self._training_started = False

    @override
    def on_train_start(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        self._training_started = True

    @override
    def on_exception(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        if not self._training_started:
            # The exception occurred before training started, for example in `setup()` or another hook
            # that runs before the checkpoint is restored. The trainer still holds the un-restored
            # initial state (global step 0), and saving it would overwrite a resumable checkpoint:
            # `ckpt_path="last"` would then pick this file and silently restart from step 0.
            return
        self._training_started = False
        # overwrite if necessary
        trainer.save_checkpoint(self.ckpt_path)

    @override
    def teardown(self, trainer: "pl.Trainer", *_: Any, **__: Any) -> None:
        self._training_started = False
        trainer.strategy.remove_checkpoint(self.ckpt_path)
