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
import os
from collections.abc import Sequence
from typing import Optional, Union

import torch
from typing_extensions import override

from lightning.fabric.accelerators.accelerator import Accelerator
from lightning.fabric.accelerators.registry import _AcceleratorRegistry
from lightning.fabric.utilities.device_parser import _check_data_type
from lightning.fabric.utilities.exceptions import MisconfigurationException


def _is_tpu_current_accelerator() -> bool:
    """Return whether PyTorch's active accelerator backend is TorchTPU (``'tpu'``)."""
    current_acc_fn = getattr(getattr(torch, "accelerator", None), "current_accelerator", None)
    if not callable(current_acc_fn):
        return False
    try:
        current = current_acc_fn()
    except RuntimeError:
        # older PyTorch versions (e.g. 2.6) raise instead of returning ``None`` when no accelerator is available
        return False
    return current is not None and current.type == "tpu"


def _prepare_tpu_distributed_launch(accelerator: Optional[Accelerator], num_processes: int, num_nodes: int = 1) -> None:
    """Populate TorchTPU's parent-process launch environment before worker processes start."""
    if not isinstance(accelerator, TPUAccelerator) or num_processes * num_nodes <= 1:
        return
    if not _is_tpu_current_accelerator():
        return
    tpu_mod = getattr(torch, "tpu", None)
    dist_mod = getattr(tpu_mod, "distributed", None) if tpu_mod is not None else None
    set_launch_env = getattr(dist_mod, "set_tpu_launch_env", None)
    if callable(set_launch_env):
        # `set_tpu_launch_env` is idempotent and preserves pre-set env vars such as
        # `TORCH_TPU_SLICEBUILDER_ADDRESSES`, so always invoke it to populate missing keys.
        set_launch_env(nproc_per_node=num_processes, nnodes=num_nodes if num_nodes > 1 else None)


def _parse_tpu_devices_str(devices: str) -> Union[int, list[int]]:
    stripped = devices.strip()
    if stripped == "-1":
        return -1
    if "," in stripped:
        parts = [part.strip() for part in stripped.split(",") if part.strip()]
        if not parts:
            raise ValueError(f"Could not parse the selected TPU devices: {devices!r}")
        try:
            return [int(part) for part in parts]
        except ValueError as ex:
            raise ValueError(f"Could not parse the selected TPU devices: {devices!r}") from ex
    try:
        return int(stripped)
    except ValueError as ex:
        raise ValueError(f"Could not parse the selected TPU devices: {devices!r}") from ex


def _validate_tpu_device_count(count: int, available_count: int) -> None:
    if available_count == 0:
        raise MisconfigurationException("TPUs requested but none are available.")
    if count < -1:
        raise ValueError(f"`devices` must be positive or -1 to use all available TPUs, got {count!r}.")
    if count > available_count and not _is_torchelastic_worker(available_count):
        raise MisconfigurationException(
            f"You requested {count} TPU devices, but this machine only has {available_count} TPUs."
        )


def _validate_tpu_device_list(device_ids: list[int], available_count: int) -> None:
    if available_count == 0:
        raise MisconfigurationException("TPUs requested but none are available.")
    if len(device_ids) != len(set(device_ids)):
        raise MisconfigurationException("Device ID's (TPU) must be unique.")
    allow_torchelastic_logical = _is_torchelastic_worker(available_count)
    for device_id in device_ids:
        if device_id < 0 or (not allow_torchelastic_logical and device_id >= available_count):
            raise MisconfigurationException(
                f"You requested TPU devices {device_ids!r}, but your machine only has {available_count} TPUs."
            )
    if device_ids != list(range(len(device_ids))):
        raise MisconfigurationException(
            f"Explicit TPU device indices {device_ids!r} are not supported by TorchTPU because each process is "
            "bound to logical device `'tpu:0'`. Pass a contiguous device count (or `-1` / `'auto'`), or set "
            "`TPU_VISIBLE_DEVICES` before starting Python."
        )


def _is_torchelastic_worker(available_count: int) -> bool:
    # Under torchrun/torchelastic, each TorchTPU worker initializes in single-device mode once distributed
    # env vars are bound, so `device_count()` reports only the worker's own device (1) rather than host count.
    return available_count == 1 and torch.distributed.is_available() and torch.distributed.is_torchelastic_launched()


class TPUAccelerator(Accelerator):
    """Accelerator for Cloud TPU devices via TorchTPU (PyTorch ``PrivateUse1`` ``'tpu'`` backend)."""

    @override
    def setup_device(self, device: torch.device) -> None:
        """
        Raises:
            ValueError:
                If the selected device is not of type ``'tpu'``.
        """
        if device.type != "tpu":
            raise ValueError(f"Device should be TPU, got {device} instead.")
        if _is_tpu_current_accelerator():
            torch.accelerator.set_device_index(device)

    @override
    def teardown(self) -> None:
        if _is_tpu_current_accelerator():
            empty_cache = getattr(torch.accelerator, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()

    @staticmethod
    @override
    def parse_devices(devices: Union[int, str, Sequence[int]]) -> Optional[list[int]]:
        """Accelerator device parsing logic."""
        _check_data_type(devices)
        if (
            devices == 0
            or (isinstance(devices, str) and devices.strip() == "0")
            or (isinstance(devices, Sequence) and not isinstance(devices, str) and len(devices) == 0)
        ):
            return None

        normalized: Union[int, Sequence[int]]
        if isinstance(devices, str):
            normalized = _parse_tpu_devices_str(devices)
            if normalized == 0:
                return None
        else:
            normalized = devices

        available_count = TPUAccelerator.auto_device_count()
        if isinstance(normalized, int):
            _validate_tpu_device_count(normalized, available_count)
            count = available_count if normalized == -1 else normalized
            return list(range(count))

        device_list = list(normalized)
        if not device_list:
            return None
        _validate_tpu_device_list(device_list, available_count)
        return device_list

    @staticmethod
    @override
    def get_parallel_devices(devices: Union[int, str, Sequence[int]]) -> list[torch.device]:
        """Gets parallel devices for the Accelerator.

        Each TorchTPU worker process binds logical device index ``0``, so multi-device runs spawn one process per
        visible TPU device and use ``torch.device("tpu", 0)`` in each worker rank.

        """
        parsed_devices = TPUAccelerator.parse_devices(devices)
        if not parsed_devices:
            raise ValueError(f"`devices` cannot be {devices!r} for TorchTPU.")
        return [torch.device("tpu", 0) for _ in parsed_devices]

    @staticmethod
    @override
    def auto_device_count() -> int:
        """Get the devices when set to auto."""
        if not _is_tpu_current_accelerator():
            return 0
        count = int(torch.accelerator.device_count())
        if _is_torchelastic_worker(count):
            local_world_size = os.environ.get("LOCAL_WORLD_SIZE")
            if local_world_size is not None:
                try:
                    parsed_local_world_size = int(local_world_size)
                except ValueError:
                    pass
                else:
                    if parsed_local_world_size > 0:
                        return parsed_local_world_size
        return count

    @staticmethod
    @override
    def is_available() -> bool:
        if not _is_tpu_current_accelerator():
            return False
        return bool(torch.accelerator.is_available())

    @staticmethod
    @override
    def name() -> str:
        return "tpu"

    @classmethod
    @override
    def register_accelerators(cls, accelerator_registry: _AcceleratorRegistry) -> None:
        # Allow overwriting an existing "tpu" entry when both Fabric and PyTorch register `TPUAccelerator`.
        accelerator_registry.register(
            cls.name(),
            cls,
            description=cls.__name__,
            override=True,
        )
