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


"""Callable-backed discrete Hilbert constraints.

This module provides a small adapter that turns a user-supplied predicate into
the standard discrete constraint interface. The callable should be compatible
with JAX array inputs and return a boolean mask over the batch dimensions.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax.numpy as jnp

from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from .abstract import AbstractDiscreteConstraint


class CallableDiscreteConstraint(AbstractDiscreteConstraint):
    """A discrete constraint implemented by a user-provided predicate.

    For a batch, reduce over the last axis to keep one decision per state.
    For example, ``lambda x: x.sum(axis=-1) == 1`` checks each row separately.
    A scalar result is valid only for a single state.

    Args:
        fn: Callable receiving a state array and returning truth values with
            shape ``states.shape[:-1]``.
        name: Optional descriptive name used for hashing and diagnostics.
        hash_key: Optional immutable, hashable key replacing callable identity.
            Reuse a key only for equivalent predicates, including captured values.

    Attributes:
        fn: Callable receiving a state array and returning truth values with
            shape ``states.shape[:-1]``.
        name: Optional descriptive name used for hashing and diagnostics.
        hash_key: Optional stable key used instead of the callable identity.
    """

    fn: Callable[[Any], Any] = field(pytree=False, compare=False)
    """Callable receiving a state array and returning truth values with shape ``states.shape[:-1]``."""
    name: str | None = field(static=True, default=None)
    """Optional descriptive name used for hashing and diagnostics."""
    hash_key: Any | None = field(static=True, default=None)
    """Optional stable key used instead of the callable identity."""

    def __call__(self, states: Any) -> jnp.ndarray:
        """Evaluates the wrapped predicate as a boolean JAX array.

        Args:
            states: State array passed directly to :attr:`fn`.

        Returns:
            Boolean array produced by the callable and coerced to ``jnp.bool_``.

        Raises:
            ValueError: If the predicate does not return one decision per state.
        """
        mask = jnp.asarray(self.fn(states), dtype=jnp.bool_)
        # Compare static shapes before a scalar or singleton axis can broadcast
        # across independent states in validation or rejection sampling.
        shape = states.shape if hasattr(states, "shape") else jnp.asarray(states).shape
        expected = shape[:-1]
        if mask.shape != expected:
            label = "" if self.name is None else f" {self.name!r}"
            raise NeuralqxValueError(
                f"CallableDiscreteConstraint{label} returned mask shape {mask.shape}, "
                f"expected {expected} for states with shape {shape}. "
                "Return one decision per state."
            )
        return mask

    def _cache_key(self) -> tuple[Any, ...]:
        # Keep explicit keys separate even when a user supplies an integer
        # equal to another predicate's id. Never call user-defined fn.__eq__.
        explicit = self.hash_key is not None
        key = self.hash_key if explicit else id(self.fn)
        return type(self), self.name, explicit, key

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CallableDiscreteConstraint):
            return NotImplemented
        return self._cache_key() == other._cache_key()

    def __hash__(self) -> int:
        """Use the same predicate identity as static argument equality."""
        return hash(self._cache_key())


__all__ = ["CallableDiscreteConstraint"]
