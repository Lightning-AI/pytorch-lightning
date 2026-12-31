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
import inspect
from typing import Any, Callable, Optional
from weakref import WeakKeyDictionary

# The keys are weak so that functions which get redefined, for example in a notebook, are not kept alive
_ARGSPEC_CACHE: WeakKeyDictionary[Callable, inspect.FullArgSpec] = WeakKeyDictionary()


def _getfullargspec(fx: Callable) -> inspect.FullArgSpec:
    # performance: this gets called for every batch and every `self.log`, and inspecting the signature is slow
    function: Any = getattr(fx, "__func__", fx)  # accessing a method creates a new object each time
    if not inspect.isfunction(function):
        return inspect.getfullargspec(fx)
    argspec = _ARGSPEC_CACHE.get(function)
    if argspec is None:
        argspec = _ARGSPEC_CACHE[function] = inspect.getfullargspec(function)
    return argspec


def is_param_in_hook_signature(
    hook_fx: Callable, param: str, explicit: bool = False, min_args: Optional[int] = None
) -> bool:
    """
    Args:
        hook_fx: the hook callable
        param: the name of the parameter to check
        explicit: whether the parameter has to be explicitly declared
        min_args: whether the `signature` has at least `min_args` parameters
    """
    if hasattr(hook_fx, "__wrapped__"):
        # in case the hook has a decorator
        hook_fx = hook_fx.__wrapped__
    parameters = _getfullargspec(hook_fx)
    args = parameters.args[1:]  # ignore `self`
    return (
        param in args
        or (not explicit and (parameters.varargs is not None))
        or (isinstance(min_args, int) and len(args) >= min_args)
    )
