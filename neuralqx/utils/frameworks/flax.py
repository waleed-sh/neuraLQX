# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Flax Linen and NNX framework adapters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import fields
from dataclasses import is_dataclass
from functools import cached_property
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxRuntimeError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from .base import AbstractModelFramework
from .base import Variables
from .base import variables_dict


def _definition_key(definition):
    # A string representation can omit fields or truncate arrays. Use
    # Flax's own immutable definition when possible. Keep unhashable model
    # instances isolated without copying their buffers back to Python.
    try:
        hash(definition)
    except TypeError:
        return None
    return type(definition), definition


def _linen_definition_key(model):
    # Linen formats the entire module on a failed hash, which can read device
    # buffers. A custom hash can also hide arrays from the hash check, leaving
    # dataclass equality to compare them elementwise. Inspect only metadata.
    pending = [model]
    seen = set()
    while pending:
        value = pending.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if isinstance(value, jax.Array) or type(value).__hash__ is None:
            return None
        if isinstance(value, tuple):
            pending.extend(value)
        elif isinstance(value, Mapping):
            pending.extend(value.values())
        elif not isinstance(value, type) and is_dataclass(value):
            pending.extend(
                getattr(value, f.name) for f in fields(value) if f.compare or f.hash
            )
    return _definition_key(model)


class FlaxLinenFramework(AbstractModelFramework):
    """Adapter for ``flax.linen.Module`` instances."""

    model: Any = field(pytree=False, compare=False)

    @property
    def name(self) -> str:
        return "flax.linen"

    @property
    def has_projector(self) -> bool:
        """Whether this model uses the native projected Linen wrapper."""
        from neuralqx.nn.projectors import ProjectedLinen

        return isinstance(self.model, ProjectedLinen)

    @cached_property
    def _model_key(self):
        return _linen_definition_key(self.model)

    def jit_cache_key(self):
        """Use the unbound module configuration, including hidden fields."""
        if type(self) is not FlaxLinenFramework:
            return super().jit_cache_key()
        # A copied adapter can own a new model. Never cache a process-local
        # object address on the adapter.
        key = self._model_key
        return type(self), id(self.model) if key is None else key

    def init(
        self,
        key: jax.Array,
        input_shape: tuple[int, ...],
        *,
        dtype: Any,
    ) -> Variables:
        dummy = jnp.zeros(input_shape, dtype=dtype)
        variables = self.model.init(key, dummy)
        return self.place_variables(variables)

    def apply_variables(
        self,
        variables: Variables,
        states: Any,
        *,
        mutable: Any = False,
        training_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = {} if training_kwargs is None else dict(training_kwargs)
        if mutable is False or mutable is None:
            return self.model.apply(variables, states, **kwargs)
        return self.model.apply(variables, states, mutable=mutable, **kwargs)

    def split_variables(self, variables: Variables) -> tuple[Any, Any]:
        if not isinstance(variables, dict) and not hasattr(variables, "keys"):
            raise NeuralqxTypeError(
                "Flax Linen variables must be a mapping with a 'params' collection."
            )
        if "params" not in variables:
            raise NeuralqxValueError(
                "Flax Linen variables must contain a 'params' collection."
            )
        params = variables["params"]
        state = {key: value for key, value in variables.items() if key != "params"}
        return params, state

    def apply_connected(
        self,
        variables,
        sources,
        targets,
        owners,
        *,
        chunk_size=None,
        training_kwargs=None,
    ):
        """Use a Linen model's explicit connected-state method when available."""
        method = getattr(self.model, "connected_log_value", None)
        if not callable(method) or training_kwargs:
            return super().apply_connected(
                variables,
                sources,
                targets,
                owners,
                chunk_size=chunk_size,
                training_kwargs=training_kwargs,
            )
        return self.model.apply(
            variables, sources, targets, owners, chunk_size=chunk_size, method=method
        )

    def merge_variables(
        self, parameters: Any, model_state: Any | None = None
    ) -> Variables:
        return variables_dict(parameters, model_state)


class FlaxNNXFramework(AbstractModelFramework):
    """Adapter for ``flax.nnx.Module`` instances.

    NNX modules are split into a static graph definition plus a parameter state
    and a non-parameter state. The state objects remain pytrees, so gradients can
    flow through parameter leaves while the graph definition stays static.
    """

    graphdef: Any = field(pytree=False, compare=False)

    supports_connections: bool = field(default=False, pytree=False)
    """Whether the model explicitly implements exact connected-state evaluation."""

    projected_model: bool = field(default=False, static=True)
    """Whether a projection wrapper can create exact amplitude nodes."""

    @property
    def has_projector(self) -> bool:
        """Whether exact nodes require squared-action output coverage."""
        return self.projected_model

    @property
    def name(self) -> str:
        return "flax.nnx"

    def jit_cache_key(self):
        """Share executables for equivalent NNX graphs with dynamic state."""
        if type(self) is not FlaxNNXFramework:
            return super().jit_cache_key()
        key = _definition_key(self.graphdef)
        return (
            type(self),
            id(self.graphdef) if key is None else key,
            self.supports_connections,
            self.has_projector,
        )

    @classmethod
    def from_model(cls, model: Any) -> tuple[FlaxNNXFramework, Variables]:
        from flax import nnx

        from neuralqx.nn.projectors import ProjectedNNX

        graphdef, params, model_state = nnx.split(model, nnx.Param, ...)
        framework = cls(
            graphdef,
            supports_connections=callable(getattr(model, "connected_log_value", None)),
            projected_model=isinstance(model, ProjectedNNX),
        )
        variables = framework.merge_variables(params, model_state)
        return framework, framework.place_variables(variables)

    def init(
        self,
        key: jax.Array,
        input_shape: tuple[int, ...],
        *,
        dtype: Any,
    ) -> Variables:
        del key, input_shape, dtype
        raise NeuralqxRuntimeError(
            "Flax NNX modules are initialized by constructing the module. "
            "Pass the initialized NNX module to as_framework(...)."
        )

    def apply_variables(
        self,
        variables: Variables,
        states: Any,
        *,
        mutable: Any = False,
        training_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        del mutable
        from flax import nnx

        params, model_state = self.split_variables(variables)
        model = nnx.merge(self.graphdef, params, model_state)
        kwargs = {} if training_kwargs is None else dict(training_kwargs)
        return model(states, **kwargs)

    def apply_connected(
        self,
        variables,
        sources,
        targets,
        owners,
        *,
        chunk_size=None,
        training_kwargs=None,
    ):
        """Merge NNX state at trace time and call its connected-state capability."""
        if not self.supports_connections or training_kwargs:
            return super().apply_connected(
                variables,
                sources,
                targets,
                owners,
                chunk_size=chunk_size,
                training_kwargs=training_kwargs,
            )
        from flax import nnx

        params, model_state = self.split_variables(variables)
        model = nnx.merge(self.graphdef, params, model_state)
        return model.connected_log_value(
            sources, targets, owners, chunk_size=chunk_size
        )

    def split_variables(self, variables: Variables) -> tuple[Any, Any]:
        if not isinstance(variables, dict):
            raise NeuralqxTypeError(
                "Flax NNX variables must be a {'params': ..., 'state': ...} dict."
            )
        if "params" not in variables:
            raise NeuralqxValueError(
                "Flax NNX variables must contain a 'params' state."
            )
        return variables["params"], variables.get("state")

    def merge_variables(
        self, parameters: Any, model_state: Any | None = None
    ) -> Variables:
        return {"params": parameters, "state": model_state}


__all__ = ["FlaxLinenFramework", "FlaxNNXFramework"]
