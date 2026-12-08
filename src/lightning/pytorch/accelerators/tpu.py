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

import torch
from typing_extensions import override

from lightning.fabric.accelerators.registry import _AcceleratorRegistry
from lightning.fabric.accelerators.tpu import (
    TPUAccelerator as FabricTPUAccelerator,
)
from lightning.fabric.accelerators.tpu import (
    _is_tpu_current_accelerator,
)
from lightning.fabric.utilities.types import _DEVICE
from lightning.pytorch.accelerators.accelerator import Accelerator
from lightning.pytorch.utilities.exceptions import MisconfigurationException


class TPUAccelerator(Accelerator, FabricTPUAccelerator):
    """Accelerator for Cloud TPU devices via TorchTPU (PyTorch ``PrivateUse1`` ``'tpu'`` backend)."""

    @override
    def setup_device(self, device: torch.device) -> None:
        """
        Raises:
            MisconfigurationException:
                If the selected device is not TPU.
        """
        if device.type != "tpu":
            raise MisconfigurationException(f"Device should be TPU, got {device} instead.")
        super().setup_device(device)

    @override
    def get_device_stats(self, device: _DEVICE) -> dict[str, Any]:
        """Gets memory statistics for the active TorchTPU device via ``torch.accelerator.memory_stats``."""
        if _is_tpu_current_accelerator():
            memory_stats = getattr(torch.accelerator, "memory_stats", None)
            if callable(memory_stats):
                return dict(memory_stats(device))
        return {}

    @staticmethod
    @override
    def name() -> str:
        return "tpu"

    @classmethod
    @override
    def register_accelerators(cls, accelerator_registry: _AcceleratorRegistry) -> None:
        # Allow overwriting the base Fabric registration so PyTorch provides its extended subclass.
        accelerator_registry.register(
            cls.name(),
            cls,
            description=cls.__name__,
            override=True,
        )
