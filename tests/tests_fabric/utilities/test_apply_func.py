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
from collections import OrderedDict, defaultdict, namedtuple
from dataclasses import dataclass, field
from enum import IntEnum
from functools import cached_property
from typing import Any

import numpy as np
import pytest
import torch
from torch import Tensor

import lightning.fabric.utilities.apply_func as apply_func_module
from lightning.fabric.utilities.apply_func import convert_tensors_to_scalars, convert_to_tensors, move_data_to_device


@pytest.mark.parametrize("should_return", [False, True])
def test_wrongly_implemented_transferable_data_type(should_return):
    class TensorObject:
        def __init__(self, tensor: Tensor, should_return: bool = True):
            self.tensor = tensor
            self.should_return = should_return

        def to(self, device):
            self.tensor.to(device)
            # simulate a user forgets to return self
            if self.should_return:
                return self
            return None

    tensor = torch.tensor(0.1)
    obj = TensorObject(tensor, should_return)
    assert obj == move_data_to_device(obj, torch.device("cpu"))


def test_convert_tensors_to_scalars():
    assert convert_tensors_to_scalars("string") == "string"
    assert convert_tensors_to_scalars(1) == 1
    assert convert_tensors_to_scalars(True) is True
    assert convert_tensors_to_scalars({"scalar": 1.0}) == {"scalar": 1.0}

    result = convert_tensors_to_scalars({"tensor": torch.tensor(2.0)})
    # note: `==` comparison as above is not sufficient, since `torch.tensor(x) == x` evaluates to truth
    assert not isinstance(result["tensor"], Tensor)
    assert result["tensor"] == 2.0

    data = {"tensor": torch.tensor([2.0])}
    result = convert_tensors_to_scalars(data)
    assert not isinstance(result["tensor"], Tensor)
    assert result["tensor"] == 2.0
    assert isinstance(data["tensor"], Tensor)
    assert data["tensor"] == 2.0

    with pytest.raises(ValueError, match="does not contain a single element"):
        convert_tensors_to_scalars({"tensor": torch.tensor([1, 2, 3])})


class SampleIntEnum(IntEnum):
    SEVEN = 7


Pair = namedtuple("Pair", ["first", "second"])


@dataclass
class SampleDataclass:
    value: Any
    extra: Any
    derived: int = field(init=False, default=9)

    @cached_property
    def cached_value(self) -> int:
        return 42


class TransferableMapping(dict):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.received_devices: list[Any] = []

    def to(self, device: Any) -> "TransferableMapping":
        moved = TransferableMapping({k: v.to(device) if isinstance(v, Tensor) else v for k, v in self.items()})
        moved.received_devices = [*self.received_devices, device]
        return moved


class RecordingTensor(Tensor):
    @staticmethod
    def __new__(cls, data: Tensor) -> "RecordingTensor":
        tensor = Tensor._make_subclass(cls, data, require_grad=data.requires_grad)
        tensor.to_calls = []  # type: ignore[attr-defined]
        return tensor

    def to(self, *args: Any, **kwargs: Any) -> Any:  # type: ignore[override]
        self.to_calls.append((args, kwargs))  # type: ignore[attr-defined]
        return super().to(*args, **kwargs)


@pytest.mark.parametrize(
    ("device", "expected_non_blocking"),
    [
        ("cpu", False),
        (torch.device("cpu"), False),
        ("meta", True),
        (torch.device("meta"), True),
    ],
)
def test_move_data_to_device_preserves_nested_structures_and_non_blocking(
    device: Any, expected_non_blocking: bool
) -> None:
    expected_device = torch.device(device) if isinstance(device, str) else device
    tensor_calls: list[dict[str, Any]] = []
    tracked_tensor = torch.tensor([1.0, 2.0])
    original_to = tracked_tensor.to

    def spy_to(*args: Any, **kwargs: Any) -> Tensor:
        tensor_calls.append(dict(kwargs))
        return original_to(*args, **kwargs)

    tracked_tensor.to = spy_to  # type: ignore[method-assign]
    subclass_tensor = RecordingTensor(torch.tensor([3.0]))
    none_returning_tensor = torch.tensor([4.0])
    none_returning_tensor.to = lambda *args, **kwargs: None  # type: ignore[method-assign]
    array = np.array([1.0, 2.0], dtype=np.float32)
    batch = {
        "tensor": tracked_tensor,
        "subclass": subclass_tensor,
        "none_tensor": none_returning_tensor,
        "list": [torch.tensor([5.0]), "text", 7, 1.5, True, None, 1 + 2j, array],
        "tuple": (torch.tensor([6.0]), Pair(torch.tensor([7.0]), "keep")),
        "ordered": OrderedDict([("a", torch.tensor([8.0]))]),
        "default": defaultdict(list, {"b": [torch.tensor([9.0])]}),
        "transferable_map": TransferableMapping({"t": torch.tensor([10.0])}),
    }

    moved = move_data_to_device(batch, device)

    assert moved is not batch
    assert moved["tensor"].device == expected_device
    assert moved["subclass"].device == expected_device
    assert moved["none_tensor"] is none_returning_tensor
    assert moved["list"][0].device == expected_device
    assert moved["list"][1:7] == ["text", 7, 1.5, True, None, 1 + 2j]
    assert moved["list"][7] is array
    assert isinstance(moved["tuple"], tuple)
    assert isinstance(moved["tuple"][1], Pair)
    assert moved["tuple"][0].device == expected_device
    assert moved["tuple"][1].first.device == expected_device
    assert moved["tuple"][1].second == "keep"
    assert isinstance(moved["ordered"], OrderedDict)
    assert moved["ordered"]["a"].device == expected_device
    assert isinstance(moved["default"], defaultdict)
    assert moved["default"].default_factory is list
    assert moved["default"]["b"][0].device == expected_device
    assert isinstance(moved["transferable_map"], TransferableMapping)
    assert moved["transferable_map"].received_devices == [expected_device]
    expected_kwargs = {"non_blocking": True} if expected_non_blocking else {}
    assert tensor_calls == [expected_kwargs]
    assert subclass_tensor.to_calls == [((expected_device,), expected_kwargs)]


@pytest.mark.parametrize("device", ["cpu", torch.device("cpu"), "meta", torch.device("meta")])
def test_convert_to_tensors_handles_builtin_and_custom_containers(device: Any) -> None:
    expected_device = torch.device(device) if isinstance(device, str) else device
    dataclass_item = SampleDataclass(
        value={"flag": True, "count": SampleIntEnum.SEVEN, "np_float": np.float64(2.5)},
        extra=np.array([1, 2], dtype=np.int32),
    )
    _ = dataclass_item.cached_value
    data = {
        "bool": True,
        "int": 4,
        "float": 1.25,
        "array": np.array([3.0, 4.0], dtype=np.float32),
        "tensor": torch.tensor([5.0]),
        "metadata": ("label", None, 1 + 2j),
        "list": [False, 2, 3.5],
        "dataclass": dataclass_item,
        "transferable_map": TransferableMapping({"step": 3, "tensor": torch.tensor([6.0])}),
    }

    converted = convert_to_tensors(data, device)

    assert converted["bool"].dtype == torch.uint8
    assert converted["bool"].device == expected_device
    assert converted["int"].dtype == torch.int
    assert converted["int"].device == expected_device
    assert converted["float"].dtype == torch.float
    assert converted["float"].device == expected_device
    assert converted["array"].dtype == torch.float32
    assert converted["array"].device == expected_device
    assert converted["tensor"].device == expected_device
    assert converted["metadata"] == ("label", None, 1 + 2j)
    assert [item.dtype for item in converted["list"]] == [torch.uint8, torch.int, torch.float]
    assert isinstance(converted["dataclass"], SampleDataclass)
    assert converted["dataclass"].derived == 9
    assert "cached_value" not in vars(converted["dataclass"])
    assert converted["dataclass"].value["flag"].dtype == torch.uint8
    assert converted["dataclass"].value["count"].dtype == torch.int
    assert converted["dataclass"].value["np_float"].dtype == torch.float
    assert converted["dataclass"].extra.dtype == torch.int32
    assert converted["dataclass"].extra.device == expected_device
    assert isinstance(converted["transferable_map"], TransferableMapping)
    assert converted["transferable_map"]["step"].dtype == torch.int
    assert converted["transferable_map"]["step"].device == expected_device
    assert converted["transferable_map"].received_devices == [expected_device]


def test_convert_to_tensors_respects_custom_conversion_dtypes(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomNumber:
        def __init__(self, value: int) -> None:
            self.value = value

    def convert_custom(item: CustomNumber, device: Any) -> Tensor:
        return torch.tensor(item.value, dtype=torch.int64, device=device)

    custom_dtypes = [*apply_func_module.CONVERSION_DTYPES, (CustomNumber, convert_custom)]
    monkeypatch.setattr(apply_func_module, "CONVERSION_DTYPES", custom_dtypes)

    result = convert_to_tensors({"custom": CustomNumber(11), "flag": True}, "cpu")

    assert isinstance(result["custom"], Tensor)
    assert result["custom"].dtype == torch.int64
    assert result["custom"].item() == 11
    assert result["flag"].dtype == torch.uint8
    assert result["flag"].item() == 1


def test_convert_tensors_to_scalars_handles_nested_and_error_cases() -> None:
    nested = {
        "list": [torch.tensor(1), torch.tensor([2.5]), "tag", None],
        "tuple": (torch.tensor(True), 3, 4.5),
        "named": Pair(torch.tensor(6), "ok"),
    }

    result = convert_tensors_to_scalars(nested)

    assert result["list"] == [1, 2.5, "tag", None]
    assert result["tuple"] == (True, 3, 4.5)
    assert isinstance(result["named"], Pair)
    assert result["named"] == Pair(6, "ok")
    assert all(not isinstance(item, Tensor) for item in (result["list"][0], result["list"][1], result["tuple"][0]))

    with pytest.raises(ValueError, match="does not contain a single element"):
        convert_tensors_to_scalars(torch.empty(0))

    with pytest.raises(RuntimeError, match="meta"):
        convert_tensors_to_scalars(torch.empty(1, device="meta"))


def test_builtin_collections_bypass_generic_apply_to_collection(monkeypatch: pytest.MonkeyPatch) -> None:
    generic_calls: list[Any] = []
    original_apply = apply_func_module.apply_to_collection

    def record_apply(*args: Any, **kwargs: Any) -> Any:
        generic_calls.append(args[1] if len(args) > 1 else kwargs.get("dtype"))
        return original_apply(*args, **kwargs)

    monkeypatch.setattr(apply_func_module, "apply_to_collection", record_apply)
    builtin_batch = {
        "tensor": torch.tensor([1.0, 2.0]),
        "nested": [{"scalar": torch.tensor(3.0), "meta": ("id", None, 4, 1.5, True)}],
        "array": np.array([5.0], dtype=np.float32),
    }

    moved = move_data_to_device(builtin_batch, torch.device("cpu"))
    converted = convert_to_tensors(builtin_batch, torch.device("cpu"))
    scalars = convert_tensors_to_scalars({"a": torch.tensor(1.0), "b": [torch.tensor(2.0), "tag"]})

    assert moved["tensor"].shape == (2,)
    assert converted["array"].shape == (1,)
    assert scalars == {"a": 1.0, "b": [2.0, "tag"]}
    assert generic_calls == [], f"Expected fast path for built-in collections, got calls: {generic_calls}"

    convert_to_tensors(OrderedDict([("flag", True), ("count", 1), ("val", 2.0), ("tensor", torch.tensor(3.0))]), "cpu")
    assert len(generic_calls) == 2, f"Expected 2 passes for custom container fallback, got {len(generic_calls)}"
