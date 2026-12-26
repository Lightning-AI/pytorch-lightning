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
"""Utilities for automatic parameters tying.

Reference:
    https://github.com/pytorch/fairseq/blob/1f7ef9ed1e1061f8c7f88f8b94c7186834398690/fairseq/trainer.py#L110-L118

"""

from typing import Any, Optional

from torch import nn


def find_shared_parameters(module: nn.Module) -> list[str]:
    """Returns a list of names of shared parameters set in the module."""
    return _find_shared_parameters(module)


def _collect_shared_parameters(module: nn.Module, seen: dict[Any, Any], prefix: str) -> bool:
    has_shared = False
    dot_prefix = f"{prefix}." if prefix else ""
    for name, param in module._parameters.items():
        if param is None:
            continue
        param_path = dot_prefix + name
        existing = seen.get(param)
        if existing is None:
            seen[param] = param_path
        elif type(existing) is list:
            existing.append(param_path)
        else:
            seen[param] = [existing, param_path]
            has_shared = True
    for name, submodule in module._modules.items():
        if submodule is not None and _collect_shared_parameters(submodule, seen, dot_prefix + name):
            has_shared = True
    return has_shared


def _collect_tied_parameters(module: nn.Module, tied_parameters: dict[Any, list[str]], prefix: str) -> None:
    dot_prefix = f"{prefix}." if prefix else ""
    for name, param in module._parameters.items():
        if param is None:
            continue
        param_prefix = dot_prefix + name
        if param not in tied_parameters:
            tied_parameters[param] = [param_prefix]
        else:
            tied_parameters[param].append(param_prefix)
    for name, submodule in module._modules.items():
        if submodule is not None:
            _collect_tied_parameters(submodule, tied_parameters, dot_prefix + name)


def _find_shared_parameters(module: nn.Module, tied_parameters: Optional[dict] = None, prefix: str = "") -> list[str]:
    if tied_parameters is None:
        seen: dict[Any, Any] = {}
        if not _collect_shared_parameters(module, seen, prefix):
            return []
        return [paths for paths in seen.values() if type(paths) is not str]
    _collect_tied_parameters(module, tied_parameters, prefix)
    return [x for x in tied_parameters.values() if len(x) > 1]


def set_shared_parameters(module: nn.Module, shared_params: list) -> nn.Module:
    for shared_param in shared_params:
        ref = _get_module_by_path(module, shared_param[0])
        for path in shared_param[1:]:
            _set_module_by_path(module, path, ref)
    return module


def _get_module_by_path(module: nn.Module, path: str) -> nn.Module:
    path = path.split(".")
    for name in path:
        module = getattr(module, name)
    return module


def _set_module_by_path(module: nn.Module, path: str, value: nn.Module) -> None:
    path = path.split(".")
    for name in path[:-1]:
        module = getattr(module, name)
    setattr(module, path[-1], value)
