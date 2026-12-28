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
"""Utilities used for collections."""

from abc import ABC
from functools import partial
from typing import TYPE_CHECKING, Any, Callable, Optional, Union

import torch
from lightning_utilities.core.apply_func import apply_to_collection
from torch import Tensor

from lightning.fabric.utilities.imports import _NUMPY_AVAILABLE
from lightning.fabric.utilities.types import _DEVICE

if TYPE_CHECKING:
    import numpy as np

_BLOCKING_DEVICE_TYPES = ("cpu", "mps")


def _from_numpy(value: "np.ndarray", device: _DEVICE) -> Tensor:
    return torch.from_numpy(value).to(device)


CONVERSION_DTYPES: list[tuple[Any, Callable[[Any, Any], Tensor]]] = [
    # bool -> uint8 as bool -> torch.bool triggers RuntimeError: Unsupported data type for NCCL process group
    (bool, partial(torch.tensor, dtype=torch.uint8)),
    (int, partial(torch.tensor, dtype=torch.int)),
    (float, partial(torch.tensor, dtype=torch.float)),
]

_EXACT_SCALAR_DTYPES: dict[type, torch.dtype] = {
    bool: torch.uint8,
    int: torch.int,
    float: torch.float,
}
_NON_CONVERTIBLE_LEAF_TYPES: frozenset[type] = frozenset((str, type(None), complex))
_NON_COLLECTION_LEAF_TYPES: frozenset[type] = frozenset((int, float, str, bool, type(None), complex))
_NUMPY_ARRAY_TYPE: Optional[type] = None

if _NUMPY_AVAILABLE:
    import numpy as np

    CONVERSION_DTYPES.append((np.ndarray, _from_numpy))
    _NUMPY_ARRAY_TYPE = np.ndarray
    _NON_COLLECTION_LEAF_TYPES = _NON_COLLECTION_LEAF_TYPES | frozenset((np.ndarray,))

_DEFAULT_CONVERSION_DTYPES: list[tuple[Any, Callable[[Any, Any], Tensor]]] = list(CONVERSION_DTYPES)
_SCALAR_CONVERSION_DTYPES: tuple[Any, ...] = tuple(src_dtype for src_dtype, _ in CONVERSION_DTYPES)


class _TransferableDataType(ABC):
    """A custom type for data that can be moved to a torch device via ``.to(...)``.

    Example:

        >>> isinstance(dict, _TransferableDataType)
        False
        >>> isinstance(torch.rand(2, 3), _TransferableDataType)
        True
        >>> class CustomObject:
        ...     def __init__(self):
        ...         self.x = torch.rand(2, 2)
        ...     def to(self, device):
        ...         self.x = self.x.to(device)
        ...         return self
        >>> isinstance(CustomObject(), _TransferableDataType)
        True

    """

    @classmethod
    def __subclasshook__(cls, subclass: Any) -> Union[bool, Any]:
        if cls is _TransferableDataType:
            to = getattr(subclass, "to", None)
            return callable(to)
        return NotImplemented


def _transfer_object(data: Any, device: _DEVICE, non_blocking: bool) -> Any:
    # Don't issue non-blocking transfers to CPU
    # Same with MPS due to a race condition bug: https://github.com/pytorch/pytorch/issues/83015
    data_output = data.to(device, non_blocking=True) if non_blocking and isinstance(data, Tensor) else data.to(device)
    if data_output is not None:
        return data_output
    # user wrongly implemented the `_TransferableDataType` and forgot to return `self`.
    return data


def _move_data_to_device(batch: Any, device: _DEVICE, non_blocking: bool) -> Any:
    data_type = type(batch)
    if data_type is Tensor:
        data_output = batch.to(device, non_blocking=True) if non_blocking else batch.to(device)
        return data_output if data_output is not None else batch
    if data_type in _NON_COLLECTION_LEAF_TYPES:
        return batch
    if data_type is dict:
        return {k: _move_data_to_device(v, device, non_blocking) for k, v in batch.items()}
    if data_type is list:
        return [_move_data_to_device(v, device, non_blocking) for v in batch]
    if data_type is tuple:
        return tuple([_move_data_to_device(v, device, non_blocking) for v in batch])
    return apply_to_collection(
        batch, dtype=_TransferableDataType, function=_transfer_object, device=device, non_blocking=non_blocking
    )


def move_data_to_device(batch: Any, device: _DEVICE) -> Any:
    """Transfers a collection of data to the given device. Any object that defines a method ``to(device)`` will be
    moved and all other objects in the collection will be left untouched.

    Args:
        batch: A tensor or collection of tensors or anything that has a method ``.to(...)``.
            See :func:`apply_to_collection` for a list of supported collection types.
        device: The device to which the data should be moved

    Return:
        the same collection but with all contained tensors residing on the new device.

    See Also:
        - :meth:`torch.Tensor.to`
        - :class:`torch.device`

    """
    if isinstance(device, str):
        device = torch.device(device)
    non_blocking = isinstance(device, torch.device) and device.type not in _BLOCKING_DEVICE_TYPES
    return _move_data_to_device(batch, device, non_blocking)


def _convert_leaf_to_tensor(value: Any, device: _DEVICE) -> Tensor:
    if isinstance(value, bool):
        return torch.tensor(value, dtype=torch.uint8, device=device)
    if isinstance(value, int):
        return torch.tensor(value, dtype=torch.int, device=device)
    if isinstance(value, float):
        return torch.tensor(value, dtype=torch.float, device=device)
    return _from_numpy(value, device)


def _convert_to_tensors(data: Any, device: _DEVICE, non_blocking: bool) -> Any:
    data_type = type(data)
    if data_type is Tensor:
        data_output = data.to(device, non_blocking=True) if non_blocking else data.to(device)
        return data_output if data_output is not None else data
    scalar_dtype = _EXACT_SCALAR_DTYPES.get(data_type)
    if scalar_dtype is not None:
        return torch.tensor(data, dtype=scalar_dtype, device=device)
    if data_type in _NON_CONVERTIBLE_LEAF_TYPES:
        return data
    if data_type is dict:
        return {k: _convert_to_tensors(v, device, non_blocking) for k, v in data.items()}
    if data_type is list:
        return [_convert_to_tensors(v, device, non_blocking) for v in data]
    if data_type is tuple:
        return tuple([_convert_to_tensors(v, device, non_blocking) for v in data])
    if data_type is _NUMPY_ARRAY_TYPE:
        return _from_numpy(data, device)
    converted = apply_to_collection(data, _SCALAR_CONVERSION_DTYPES, _convert_leaf_to_tensor, device=device)
    return apply_to_collection(
        converted, dtype=_TransferableDataType, function=_transfer_object, device=device, non_blocking=non_blocking
    )


def convert_to_tensors(data: Any, device: _DEVICE) -> Any:
    if CONVERSION_DTYPES != _DEFAULT_CONVERSION_DTYPES:
        for src_dtype, conversion_func in CONVERSION_DTYPES:
            data = apply_to_collection(data, src_dtype, conversion_func, device=device)
        return move_data_to_device(data, device)
    if isinstance(device, str):
        device = torch.device(device)
    non_blocking = isinstance(device, torch.device) and device.type not in _BLOCKING_DEVICE_TYPES
    return _convert_to_tensors(data, device, non_blocking)


def _tensor_to_scalar(value: Tensor) -> Union[int, float, bool]:
    try:
        return value.item()
    except RuntimeError:
        if value.numel() != 1:
            raise ValueError(
                f"The metric `{value}` does not contain a single element, thus it cannot be converted to a scalar."
            ) from None
        raise


def convert_tensors_to_scalars(data: Any) -> Any:
    """Recursively walk through a collection and convert single-item tensors to scalar values.

    Raises:
        ValueError:
            If tensors inside ``metrics`` contains multiple elements, hence preventing conversion to a scalar.

    """
    data_type = type(data)
    if data_type is Tensor:
        return _tensor_to_scalar(data)
    if data_type in _NON_COLLECTION_LEAF_TYPES:
        return data
    if data_type is dict:
        return {k: convert_tensors_to_scalars(v) for k, v in data.items()}
    if data_type is list:
        return [convert_tensors_to_scalars(v) for v in data]
    if data_type is tuple:
        return tuple([convert_tensors_to_scalars(v) for v in data])
    return apply_to_collection(data, Tensor, _tensor_to_scalar)
