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
from collections.abc import Iterable

import pytest
import torch
from torch.utils.data import BatchSampler, SequentialSampler, SubsetRandomSampler

from lightning.fabric import Fabric
from lightning.fabric.utilities.data import has_len
from lightning.fabric.utilities.distributed import DistributedSamplerWrapper
from lightning.pytorch import LightningModule, Trainer, seed_everything
from lightning.pytorch.overrides.distributed import (
    UnrepeatedDistributedSampler,
    UnrepeatedDistributedSamplerWrapper,
    _IndexBatchSamplerWrapper,
)
from lightning.pytorch.trainer.states import RunningStage
from tests_pytorch.helpers.runif import RunIf


class MyModel(LightningModule):
    def setup(self, stage: str) -> None:
        self.layer = torch.nn.Linear(1, 1)
        weights = self.layer.weight.item(), self.layer.bias.item()
        self.rank_0_weights = self.trainer.strategy.broadcast(weights)

    def test_step(self, batch, batch_idx):
        current = self.layer.weight.item(), self.layer.bias.item()
        assert self.rank_0_weights == current
        gathered = self.all_gather(current)
        # the weights have been synced
        assert all(torch.all(t == t[0]) for t in gathered), gathered


@RunIf(standalone=True)
def test_params_synced_during_nonfit():
    model = MyModel()
    trainer = Trainer(
        barebones=True,
        devices=2,
        accelerator="cpu",
        strategy="ddp",
    )
    trainer.test(model, [0])


@pytest.mark.parametrize("shuffle", [False, True])
def test_unrepeated_distributed_sampler(shuffle):
    """Test each rank will receive a different number of elements."""
    seed_everything(42)
    world_size = 4
    samplers = []
    dataset = range(103)
    for rank in range(world_size):
        samplers.append(UnrepeatedDistributedSampler(dataset, rank=rank, num_replicas=world_size, shuffle=shuffle))

    indices = [list(s) for s in samplers]
    assert len(indices[0]) == 26
    assert len(indices[1]) == 26
    assert len(indices[2]) == 26
    assert len(indices[3]) == 25

    assert indices[0][-1] == 18 if shuffle else 100
    assert indices[1][-1] == 30 if shuffle else 101
    assert indices[2][-1] == 29 if shuffle else 102
    assert indices[3][-1] == 35 if shuffle else 99


def test_index_batch_sampler():
    """Test `IndexBatchSampler` properly extracts indices."""
    dataset = range(15)
    sampler = SequentialSampler(dataset)
    batch_sampler = BatchSampler(sampler, 3, False)
    index_batch_sampler = _IndexBatchSamplerWrapper(batch_sampler)

    assert batch_sampler.batch_size == index_batch_sampler.batch_size
    assert batch_sampler.drop_last == index_batch_sampler.drop_last
    assert batch_sampler.sampler is sampler
    assert index_batch_sampler.sampler is sampler
    assert list(index_batch_sampler) == index_batch_sampler.seen_batch_indices
    assert list(index_batch_sampler) == list(batch_sampler)

    assert isinstance(index_batch_sampler, Iterable)
    assert has_len(index_batch_sampler)

    iterator = iter(index_batch_sampler)
    assert index_batch_sampler.seen_batch_indices == []
    b0 = next(iterator)
    assert b0 == [0, 1, 2]
    assert index_batch_sampler.seen_batch_indices == [b0]
    b1 = next(iterator)
    assert b1 == [3, 4, 5]
    assert index_batch_sampler.seen_batch_indices == [b0, b1]


@RunIf(standalone=True, skip_windows=True)
@pytest.mark.parametrize("wrapper_cls", [DistributedSamplerWrapper, UnrepeatedDistributedSamplerWrapper])
def test_shuffled_sampler_changes_rank_assignment(wrapper_cls):
    """Two identical permutations of two items always cancel, even though coverage is complete."""
    fabric = Fabric(accelerator="cpu", devices=2, strategy="ddp")
    fabric.launch()
    for seed in (0, 2**32 - 1):
        sampler = wrapper_cls(SubsetRandomSampler([0, 1]), shuffle=True, seed=seed)
        seen = set()
        for epoch in range(10):
            sampler.set_epoch(epoch)
            state = torch.get_rng_state()
            indices = list(sampler)
            assert indices == list(sampler)
            assert torch.equal(state, torch.get_rng_state())
            assert sorted(fabric.all_gather(torch.tensor(indices)).flatten().tolist()) == [0, 1]
            seen.update(indices)
        assert seen == {0, 1}


@pytest.mark.parametrize("sampler_cls", [torch.utils.data.RandomSampler, torch.utils.data.SubsetRandomSampler])
def test_unrepeated_sampler_randomness(sampler_cls):
    data = range(31)
    for epoch in (0, 1):
        shards = []
        for rank in range(2):
            sampler = UnrepeatedDistributedSamplerWrapper(
                sampler_cls(data), num_replicas=2, rank=rank, shuffle=True, seed=42
            )
            sampler.set_epoch(epoch)
            torch.rand(rank + 1)
            state = torch.get_rng_state()
            shards.append(list(sampler))
            assert torch.equal(torch.get_rng_state(), state)
        assert [len(shard) for shard in shards] == [16, 15]
        assert sorted(shards[0] + shards[1]) == list(data)


@pytest.mark.parametrize("strategy", ["ddp_spawn", pytest.param("ddp_fork", marks=RunIf(skip_windows=True))])
def test_predict_multiprocessing_sampler_order(strategy):
    trainer = Trainer(accelerator="cpu", devices=2, strategy=strategy)
    data = range(32)
    sampler = torch.utils.data.SubsetRandomSampler(data)
    wrapped = trainer._data_connector._resolve_sampler(
        torch.utils.data.DataLoader(data, sampler=sampler), shuffle=False, mode=RunningStage.PREDICTING
    )
    with torch.random.fork_rng(devices=[]):
        expected = list(sampler)
    assert list(wrapped) == expected[::2]
