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
import math
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset

from lightning.fabric import Fabric


@pytest.mark.parametrize("dry_run", [False, True])
def test_kfold_validation_loss(dry_run, monkeypatch, capsys):
    """The mean loss should only include the samples evaluated in this fold."""
    monkeypatch.syspath_prepend(Path(__file__).resolve().parents[2])
    from examples.fabric.kfold_cv.train_fabric import validate_dataloader

    fabric = Fabric(accelerator="cpu", devices=1)
    dataset = TensorDataset(torch.zeros(25, 10), torch.zeros(25, dtype=torch.long))
    loader = DataLoader(dataset, batch_size=3, sampler=SubsetRandomSampler(range(5)))
    accuracy = Mock()
    accuracy.compute.return_value = 1.0

    validate_dataloader(torch.nn.LogSoftmax(dim=1), loader, fabric, Namespace(dry_run=dry_run), 0, accuracy)

    assert accuracy.update.call_count == (1 if dry_run else 2)
    assert f"Average loss: {math.log(10):.4f}" in capsys.readouterr().out
