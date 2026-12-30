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


"""Bounded batches of physical matrix rows shared by the exact solvers."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from functools import partial
from inspect import signature
from operator import index

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.hilbert import SU2GaugeInvariantHilbert
from neuralqx.operator import DiscreteOperator
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError


def positive_int(value, name: str) -> int:
    """Parse a static size without accepting booleans or truncating fractions."""
    if isinstance(value, (bool, np.bool_)):
        raise NeuralqxTypeError(f"{name} must be a positive integer.")
    try:
        n = index(value)
    except TypeError as error:
        raise NeuralqxTypeError(f"{name} must be a positive integer.") from error
    if n < 1:
        raise NeuralqxValueError(f"{name} must be a positive integer.")
    return n


def hermitian_tolerance(dtype) -> float:
    """Relative allowance for roundoff after summing repeated connections."""
    return 32 * np.finfo(dtype).eps


@jax.jit
def _ordered_basis(basis):
    # Keep the original indices. The exact enumerator defines the public order.
    order = jnp.lexsort(basis.T[::-1])
    return basis[order], order


def _lookup(table, targets):
    """Search an exact spin network basis without a targets-by-basis array."""
    basis, order = table
    n = len(basis)
    shape = targets.shape[:-1]

    def narrow(_, bounds):
        lo, hi = bounds
        mid = lo + (hi - lo) // 2
        row = basis[mid]
        first = jnp.argmax(row != targets, axis=-1, keepdims=True)
        less = jnp.take_along_axis(row < targets, first, axis=-1)[..., 0]
        return jnp.where(less, mid + 1, lo), jnp.where(less, hi, mid)

    lo, _ = jax.lax.fori_loop(
        0,
        (n - 1).bit_length(),
        narrow,
        (jnp.zeros(shape, jnp.int32), jnp.full(shape, n - 1, jnp.int32)),
    )
    lo = jnp.minimum(lo, n - 1)
    return order[lo], jnp.all(basis[lo] == targets, axis=-1)


@partial(jax.jit, static_argnums=(0,))
def _columns(space, states, targets, values, table):
    # The padding of a discrete operator need not encode a valid configuration.
    targets = jnp.where((values != 0)[..., None], targets, states[:, None, :])
    if table is not None:
        columns, membership = _lookup(table, targets)
    else:
        membership = space.is_valid(targets)
        columns = space.states_to_numbers(targets)
    if (
        columns.shape != values.shape
        or membership.shape != values.shape
        or not jnp.issubdtype(columns.dtype, jnp.integer)
        or membership.dtype != jnp.bool_
    ):
        raise NeuralqxValueError(
            "Each connection requires one integer basis label and one validity flag."
        )
    valid = jnp.all(membership & (columns >= 0) & (columns < space.n_states))
    valid = valid & jnp.all(jnp.isfinite(values))
    return columns.astype(jnp.int32), valid


@dataclass(frozen=True)
class BasisPlan:
    """Enumerate rows lazily so allocation limits can be checked up front."""

    operator: DiscreteOperator
    size: int
    dtype: np.dtype
    chunk_size: int

    @property
    def row_bytes(self) -> int:
        """Estimated storage for a source, its targets, indices and coefficients."""
        space = self.operator.hilbert
        state_bytes = int(space.size) * np.dtype(space.dtype).itemsize
        return state_bytes + int(self.operator.max_conn_size) * (
            state_bytes + self.dtype.itemsize + 4
        )

    def blocks(self) -> Iterator[tuple[int, jax.Array, jax.Array, jax.Array]]:
        """Yield start row, padded column numbers, coefficients and one validity flag."""
        space = self.operator.hilbert
        basis = table = None
        if isinstance(space, SU2GaugeInvariantHilbert):
            basis = space.all_states(max_states=self.size)
            table = _ordered_basis(basis)
        else:
            # Custom spaces can implement the original one-argument decoder.
            decode = space.numbers_to_states
            options = (
                {"validate": False}
                if "validate" in signature(decode).parameters
                else {}
            )
        for first in range(0, self.size, self.chunk_size):
            stop = min(first + self.chunk_size, self.size)
            if basis is None:
                labels = jnp.arange(first, stop, dtype=jnp.int32)
                states = decode(labels, **options)
            else:
                states = basis[first:stop]
            if states.shape != (stop - first, space.size):
                raise NeuralqxValueError("Invalid shape for decoded basis states.")
            targets, values = self.operator.get_conn_padded(states, use_streaming=False)
            expected = (stop - first, self.operator.max_conn_size)
            if targets.shape != (*expected, space.size) or values.shape != expected:
                raise NeuralqxValueError("Invalid padded operator row shapes.")
            if jnp.iscomplexobj(values) and self.dtype.kind != "c":
                raise NeuralqxValueError(
                    "Complex matrix elements require a complex operator dtype."
                )
            values = jnp.asarray(values, dtype=self.dtype)
            columns, valid = _columns(space, states, targets, values, table)
            yield first, columns, values, valid


def prepare(operator, *, max_states, chunk_size, compute_eigenvectors) -> BasisPlan:
    """Validate a linear action without constructing a matrix or drawing samples."""
    if not isinstance(operator, DiscreteOperator):
        raise NeuralqxTypeError(
            "Exact diagonalisation requires a discrete operator with matrix rows."
        )
    if type(compute_eigenvectors) is not bool:
        raise NeuralqxTypeError("compute_eigenvectors must be a boolean.")
    max_states = positive_int(max_states, "max_states")
    chunk_size = positive_int(chunk_size, "chunk_size")
    space = operator.hilbert
    if not space.is_indexable:
        raise NeuralqxValueError(
            "Exact diagonalisation requires an indexable Hilbert space."
        )
    size = positive_int(space.n_states, "Hilbert space dimension")
    if size > max_states:
        raise NeuralqxValueError(
            f"Hilbert space dimension {size} exceeds max_states={max_states}."
        )
    dtype = np.dtype(jax.dtypes.canonicalize_dtype(operator.dtype))
    if dtype.kind in "biu":
        dtype = np.dtype(jnp.float64 if jax.config.x64_enabled else jnp.float32)
    else:
        dtype = np.dtype(jnp.result_type(dtype, jnp.float32))
    return BasisPlan(operator, size, dtype, min(size, chunk_size))
