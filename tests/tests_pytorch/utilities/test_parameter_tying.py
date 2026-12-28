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
from typing import Any

import pytest
import torch
from torch import nn

import lightning.pytorch.utilities.parameter_tying as parameter_tying_module
from lightning.pytorch.demos.boring_classes import BoringModel
from lightning.pytorch.utilities import find_shared_parameters, set_shared_parameters
from lightning.pytorch.utilities.parameter_tying import _find_shared_parameters


class ParameterSharingModule(BoringModel):
    def __init__(self):
        super().__init__()
        self.layer_1 = nn.Linear(32, 10, bias=False)
        self.layer_2 = nn.Linear(10, 32, bias=False)
        self.layer_3 = nn.Linear(32, 10, bias=False)
        self.layer_3.weight = self.layer_1.weight

    def forward(self, x):
        x = self.layer_1(x)
        x = self.layer_2(x)
        return self.layer_3(x)


@pytest.mark.parametrize(
    ("model", "expected_shared_params"),
    [(BoringModel, []), (ParameterSharingModule, [["layer_1.weight", "layer_3.weight"]])],
)
def test_find_shared_parameters(model, expected_shared_params):
    assert expected_shared_params == find_shared_parameters(model())


def test_set_shared_parameters():
    model = ParameterSharingModule()
    set_shared_parameters(model, [["layer_1.weight", "layer_3.weight"]])

    assert torch.all(torch.eq(model.layer_1.weight, model.layer_3.weight))

    class SubModule(nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.layer = layer

        def forward(self, x):
            return self.layer(x)

    class NestedModule(BoringModel):
        def __init__(self):
            super().__init__()
            self.layer = nn.Linear(32, 10, bias=False)
            self.net_a = SubModule(self.layer)
            self.layer_2 = nn.Linear(10, 32, bias=False)
            self.net_b = SubModule(self.layer)

        def forward(self, x):
            x = self.net_a(x)
            x = self.layer_2(x)
            return self.net_b(x)

    model = NestedModule()
    set_shared_parameters(model, [["layer.weight", "net_a.layer.weight", "net_b.layer.weight"]])

    assert torch.all(torch.eq(model.net_a.layer.weight, model.net_b.layer.weight))


def test_find_shared_parameters_preserves_first_occurrence_order_and_edge_cases() -> None:
    class ComplexTiedModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.root_weight = nn.Parameter(torch.ones(4, 4))
            self.register_parameter("empty_param", None)
            self.first = nn.Linear(4, 4, bias=False)
            self.second = nn.Linear(4, 4)
            self.third = nn.Linear(4, 4)
            self.optional = None
            self.shared_block = nn.Linear(4, 4)
            self.shared_block_alias = self.shared_block
            self.fourth = nn.Linear(4, 4, bias=False)
            self.fifth = nn.Linear(4, 4, bias=False)

            self.first.weight = self.root_weight
            self.third.weight = self.second.weight
            self.fourth.weight = self.second.weight
            self.fifth.weight = self.root_weight

    model = ComplexTiedModel()

    shared = find_shared_parameters(model)

    assert shared == [
        ["root_weight", "first.weight", "fifth.weight"],
        ["second.weight", "third.weight", "fourth.weight"],
        ["shared_block.weight", "shared_block_alias.weight"],
        ["shared_block.bias", "shared_block_alias.bias"],
    ]
    assert find_shared_parameters(nn.Module()) == []


def test_find_shared_parameters_supports_explicit_prefix_and_tied_dict() -> None:
    class PairModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_parameter("empty_param", None)
            self.a = nn.Linear(4, 4, bias=False)
            self.b = nn.Linear(4, 4, bias=False)
            self.add_module("empty_submodule", None)
            self.b.weight = self.a.weight

    model = PairModel()
    external_param = model.a.weight
    tied_dict: dict[Any, list[str]] = {external_param: ["external.weight"]}

    prefixed = _find_shared_parameters(model, prefix="net")
    with_dict = _find_shared_parameters(model, tied_parameters=tied_dict, prefix="net")

    assert prefixed == [["net.a.weight", "net.b.weight"]]
    assert with_dict == [["external.weight", "net.a.weight", "net.b.weight"]]
    assert tied_dict[external_param] == ["external.weight", "net.a.weight", "net.b.weight"]


def test_find_shared_parameters_scans_tied_entries_once_not_per_submodule(monkeypatch: pytest.MonkeyPatch) -> None:
    class CountingDict(dict):
        def __init__(self) -> None:
            super().__init__()
            self.values_calls = 0

        def values(self) -> Any:
            self.values_calls += 1
            return super().values()

    model = nn.Sequential(*[nn.Linear(4, 4) for _ in range(12)])
    model[-1].weight = model[0].weight
    entry_calls = 0
    original_find = parameter_tying_module._find_shared_parameters

    def spy_find(*args: Any, **kwargs: Any) -> Any:
        nonlocal entry_calls
        entry_calls += 1
        return original_find(*args, **kwargs)

    monkeypatch.setattr(parameter_tying_module, "_find_shared_parameters", spy_find)
    counting_dict = CountingDict()

    shared_default = find_shared_parameters(model)
    shared_with_dict = _find_shared_parameters(model, tied_parameters=counting_dict)

    assert shared_default == [["0.weight", "11.weight"]]
    assert shared_with_dict == [["0.weight", "11.weight"]]
    assert entry_calls == 1, f"Expected non-recursive top-level entry into _find_shared_parameters, got {entry_calls}"
    assert counting_dict.values_calls == 1, (
        f"Expected single scan over tied_parameters.values(), got {counting_dict.values_calls}"
    )
