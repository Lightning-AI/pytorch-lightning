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
"""Utilities for Argument Parsing within Lightning Components."""

import inspect
import os
from argparse import Namespace
from ast import literal_eval
from collections.abc import Iterable
from contextlib import suppress
from functools import wraps
from typing import Any, Callable, Optional, TypeVar, cast

_T = TypeVar("_T", bound=Callable[..., Any])


def _parse_env_variables(
    cls: type, template: str = "PL_%(cls_name)s_%(cls_argument)s", arg_names: Optional[Iterable[str]] = None
) -> Namespace:
    """Parse environment arguments if they are defined.

    Args:
        cls: The class whose (upper-cased) name is used in the environment variable names.
        template: The template for the environment variable names.
        arg_names: The argument names to look up. Defaults to the parameters of ``cls``'s signature.

    Examples:

        >>> from lightning.pytorch import Trainer
        >>> _parse_env_variables(Trainer)
        Namespace()
        >>> import os
        >>> os.environ["PL_TRAINER_DEVICES"] = '42'
        >>> os.environ["PL_TRAINER_BLABLABLA"] = '1.23'
        >>> _parse_env_variables(Trainer)
        Namespace(devices=42)
        >>> del os.environ["PL_TRAINER_DEVICES"]

    """
    env_args = {}
    if arg_names is None:
        arg_names = inspect.signature(cls).parameters
    for arg_name in arg_names:
        env = template % {"cls_name": cls.__name__.upper(), "cls_argument": arg_name.upper()}
        val = os.environ.get(env)
        if not (val is None or val == ""):
            # todo: specify the possible exception
            with suppress(Exception):
                # converting to native types like int/float/bool
                val = literal_eval(val)
            env_args[arg_name] = val
    return Namespace(**env_args)


def _defaults_from_env_vars(fn: _T) -> _T:
    # use the arguments of the decorated function, not the ones of `self.__class__`: a subclass can define an
    # `__init__` with a different signature that calls the decorated function through `super().__init__()`
    fn_params = list(inspect.signature(fn).parameters.values())[1:]  # skip `self`
    fn_arg_names = [p.name for p in fn_params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]

    @wraps(fn)
    def insert_env_defaults(self: Any, *args: Any, **kwargs: Any) -> Any:
        cls = self.__class__  # get the class
        if args:  # in case any args passed move them to kwargs
            kwargs.update(dict(zip(fn_arg_names, args)))
        env_variables = vars(_parse_env_variables(cls, arg_names=fn_arg_names))
        # update the kwargs by env variables
        kwargs = dict(list(env_variables.items()) + list(kwargs.items()))

        # all args were already moved to kwargs
        return fn(self, **kwargs)

    return cast(_T, insert_env_defaults)
