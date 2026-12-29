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
import pytest
import torch

from lightning.pytorch.plugins.layer_sync import TorchSyncBatchNorm


@pytest.mark.parametrize("training", [True, False])
def test_torch_sync_batchnorm_revert_keeps_training_mode(training):
    model = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4)).train(training)
    layer_sync = TorchSyncBatchNorm()

    model = layer_sync.apply(model)
    assert isinstance(model[1], torch.nn.SyncBatchNorm)
    model = layer_sync.revert(model)

    assert not isinstance(model[1], torch.nn.SyncBatchNorm)
    assert model.training is training
    assert model[1].training is training
