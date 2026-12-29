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


"""Framework adapter interfaces for variational models."""

from __future__ import annotations

import abc
from dataclasses import dataclass
from functools import cached_property
from typing import Any

import jax
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import StructABCMeta
from neuralqx.utils.typing import Variables


class AbstractModelFramework(Struct, metaclass=StructABCMeta):
    """Framework-neutral interface used by variational states."""

    @property
    def has_projector(self) -> bool:
        """Whether amplitude projection can introduce exact wavefunction nodes."""
        return False

    @property
    @abc.abstractmethod
    def name(self) -> str:
        """Short framework name."""

    @abc.abstractmethod
    def init(
        self,
        key: jax.Array,
        input_shape: tuple[int, ...],
        *,
        dtype: Any,
    ) -> Variables:
        """Initialise framework variables for a dummy input shape."""

    @abc.abstractmethod
    def apply_variables(
        self,
        variables: Variables,
        states: Any,
        *,
        mutable: Any = False,
        training_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Evaluate the model on a batch of flat Hilbert states."""

    @abc.abstractmethod
    def split_variables(self, variables: Variables) -> tuple[Any, Any]:
        """Return ``(parameters, model_state)`` from framework variables."""

    @abc.abstractmethod
    def merge_variables(
        self, parameters: Any, model_state: Any | None = None
    ) -> Variables:
        """Build framework variables from parameters and non-parameter state."""

    def place_variables(self, variables: Variables) -> Variables:
        """Normalize the variable container while retaining array placements.

        Tensor-parallel adapters override this hook to apply their model's
        partition plan. Ordinary frameworks preserve user-supplied shardings.
        """
        parameters, model_state = self.split_variables(variables)
        return self.merge_variables(parameters, model_state)

    def parameters_from_variables(self, variables: Variables) -> Any:
        """Extract only trainable parameters."""
        parameters, _model_state = self.split_variables(variables)
        return parameters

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
        """Evaluate connected states through the ordinary model by default.

        Adapters may override this method when their model exposes an exact
        connected-state evaluator. The fallback preserves custom frameworks.
        """
        from neuralqx.jax.streaming import apply_batched

        def apply(variables, states):
            return self.apply_variables(
                variables, states, training_kwargs=training_kwargs
            )

        return apply_batched(apply, variables, targets, chunk_size=chunk_size)

    def model_state_from_variables(self, variables: Variables) -> Any:
        """Extract non-trainable framework state."""
        _parameters, model_state = self.split_variables(variables)
        return model_state

    def __eq__(self, other: object) -> bool:
        """Use the same model identity for static adapters and their wrappers."""
        if type(self) is not type(other):
            return NotImplemented
        # A hash collision must still compare the complete static definition.
        return self is other or self.jit_cache_key() == other.jit_cache_key()

    def __hash__(self) -> int:
        return hash(self.jit_cache_key())

    def jit_cache_key(self) -> Any:
        """Describe all static choices made by the compiled model adapter.

        Static fields compare by value and opaque fields by identity, just
        as they do when JAX traces the adapter as a pytree. Subclasses can
        supply a more precise key for an immutable model definition.
        """
        leaves, structure = jax.tree.flatten(self)
        # A static callable captures dynamic adapter leaves as constants.
        # A tree definition alone would silently substitute another model's
        # values. The wrapper keeps its framework alive for the key lifetime.
        return (type(self), id(self)) if leaves else (type(self), structure)


def variables_dict(parameters: Any, model_state: Any | None = None) -> dict[str, Any]:
    """Build a Flax-style variable dictionary."""
    out = {"params": parameters}
    if model_state is not None:
        out.update(dict(model_state))
    return out


@dataclass(frozen=True)
class FrameworkApply:
    """Stable static callable for framework model evaluation inside JIT kernels."""

    framework: AbstractModelFramework
    training_kwargs: tuple[tuple[str, Any], ...] = ()

    def __reduce__(self):
        # Rebuild process-local cache keys and hashes after copying or unpickling.
        return type(self), (self.framework, self.training_kwargs)

    @property
    def has_projector(self) -> bool:
        """Expose the need for projected-support initialization to samplers."""
        return self.framework.has_projector

    def __call__(self, variables: Variables, states: Any) -> Any:
        return self.framework.apply_variables(
            variables,
            states,
            mutable=False,
            training_kwargs=dict(self.training_kwargs),
        )

    def connected_log_value(
        self, variables, sources, targets, owners, *, chunk_size=None
    ):
        """Dispatch exact connected-state reuse through the framework adapter."""
        return self.framework.apply_connected(
            variables,
            sources,
            targets,
            owners,
            chunk_size=chunk_size,
            training_kwargs=dict(self.training_kwargs),
        )

    @cached_property
    def _key(self):
        return type(self), self.framework.jit_cache_key(), self.training_kwargs

    @cached_property
    def _key_hash(self):
        # Deep model graphs are immutable for the lifetime of the adapter.
        # Cache the hash, but always compare the complete key on a collision.
        return hash(self._key)

    def __hash__(self) -> int:
        return self._key_hash

    def __eq__(self, other: Any) -> bool:
        return self is other or (type(other) is type(self) and self._key == other._key)


@dataclass(frozen=True)
class FrameworkMerge:
    """Stable static callable for framework variable assembly inside JIT kernels."""

    framework: AbstractModelFramework

    def __reduce__(self):
        return type(self), (self.framework,)

    def __call__(self, parameters: Any, model_state: Any | None = None) -> Variables:
        return self.framework.merge_variables(parameters, model_state)

    @cached_property
    def _key(self):
        return type(self), self.framework.jit_cache_key()

    @cached_property
    def _key_hash(self):
        return hash(self._key)

    def __hash__(self) -> int:
        return self._key_hash

    def __eq__(self, other: Any) -> bool:
        return self is other or (type(other) is type(self) and self._key == other._key)


def static_training_kwargs(
    mapping: dict[str, Any] | None,
) -> tuple[tuple[str, Any], ...]:
    """Return a hashable, deterministic representation of training kwargs."""
    if not mapping:
        return ()
    return tuple(
        sorted((str(key), _static_value(value)) for key, value in mapping.items())
    )


def _static_value(value: Any) -> Any:
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


__all__ = [
    "AbstractModelFramework",
    "FrameworkApply",
    "FrameworkMerge",
    "Variables",
    "static_training_kwargs",
    "variables_dict",
]
