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


"""Dense Hermitian diagonalisation on a single JAX device."""

from functools import partial

import jax.numpy as jnp

import jax
from neuralqx.operator import DiscreteOperator
from neuralqx.utils.errors import NeuralqxMemoryError
from neuralqx.utils.errors import NeuralqxRuntimeError
from neuralqx.utils.errors import NeuralqxValueError

from ._common import BasisPlan
from ._common import hermitian_tolerance
from ._common import positive_int
from ._common import prepare


@partial(jax.jit, donate_argnums=(0,))
def _insert_rows(matrix, valid, first, columns, values, block_valid):
    """Accumulate paths ending at the same ket, reusing the dense buffer."""
    rows = first + jnp.arange(columns.shape[0], dtype=jnp.int32)[:, None]
    return matrix.at[rows, columns].add(values), valid & block_valid


@jax.jit
def _matrix_checks(matrix, valid):
    scale = jnp.max(jnp.abs(matrix))
    defect = jnp.max(jnp.abs(matrix - matrix.conj().T))
    return (
        valid & jnp.isfinite(scale),
        defect <= hermitian_tolerance(matrix.dtype) * scale,
    )


def _assemble(plan: BasisPlan, max_bytes: int) -> jax.Array:
    n = plan.size
    # JAX's eigenvalues-only implementation may also compute eigenvectors.
    required = (2 * n * n + n) * plan.dtype.itemsize + plan.chunk_size * plan.row_bytes
    if required > max_bytes:
        raise NeuralqxMemoryError(
            f"Dense diagonalisation of {n} states needs an estimated {required:,} "
            f"bytes, exceeding max_bytes={max_bytes:,}. Reduce chunk_size to "
            "limit row storage or increase max_bytes if sufficient memory is available."
        )

    matrix = jnp.zeros((n, n), dtype=plan.dtype)
    valid = jnp.asarray(True)
    for first, columns, values, block_valid in plan.blocks():
        matrix, valid = _insert_rows(matrix, valid, first, columns, values, block_valid)
    # Synchronise once for the complete matrix, never once per chunk.
    finite, hermitian = jax.device_get(_matrix_checks(matrix, valid))
    if not finite:
        raise NeuralqxValueError(
            "Operator rows contain invalid basis states or non-finite matrix elements."
        )
    if not hermitian:
        raise NeuralqxValueError("The assembled operator matrix must be Hermitian.")
    return matrix


def full_ed(
    operator: DiscreteOperator,
    *,
    compute_eigenvectors: bool = False,
    max_states: int = 16_384,
    max_bytes: int = 1 << 30,
    chunk_size: int = 1_024,
) -> jax.Array | tuple[jax.Array, jax.Array]:
    r"""Compute the full spectrum of a Hermitian operator on one JAX device.

    For a Hilbert space of dimension $D$, the matrix requires $O(D^2)$
    storage and diagonalisation takes $O(D^3)$ work. Construction adds
    all contributions to the same matrix element before checking that
    $H = H^\dagger$ to working precision. The solver uses the lower triangle.

    Args:
        operator: Real symmetric or complex Hermitian discrete operator on
            an indexable Hilbert space. The numerical matrix is checked
            independently of the operator's Hermiticity flag.
        compute_eigenvectors: Also return an orthonormal eigenbasis.
        max_states: Maximum permitted Hilbert space dimension.
        max_bytes: Limit in bytes on the estimated storage for two dense
            matrices, the spectrum and one batch of operator rows. Leave
            additional memory for the backend's solver workspace and any
            internal temporaries of the operator.
        chunk_size: Maximum number of basis rows constructed together.
            Smaller batches reduce temporary storage during assembly.

    Returns:
        Eigenvalues in ascending order, repeated according to multiplicity.
        With `compute_eigenvectors=True`, returns `(values, vectors)` where
        column `vectors[:, i]` belongs to `values[i]`. Rows follow the basis
        order of `operator.hilbert.all_states()`. Eigenvector phases and the
        choice of basis within a degenerate eigenspace are arbitrary.
        The arrays stay on the JAX device. Validation reads scalar results
        on the host, so call this function outside JAX transformations.

    Raises:
        TypeError: An argument has an unsupported type.
        ValueError: A limit is invalid, the basis cannot be indexed or
            the operator does not define a finite Hermitian matrix.
        MemoryError: The estimated allocation exceeds `max_bytes`.
        RuntimeError: The eigensolver returned non-finite values.

    Examples:
        For a single edge with charges $-1, 0, 1$, the squared charge
        has spectrum $0, 1, 1$. The first column is a zero-charge state.

        ```python
        import neuralqx as nqx
        from neuralqx.operator.prebuilt.wcl import NumberOperator

        graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
        space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
        charge = NumberOperator(space, edge=0)
        energies, vectors = nqx.exact.full_ed(charge @ charge, compute_eigenvectors=True)
        ```
    """
    max_bytes = positive_int(max_bytes, "max_bytes")
    plan = prepare(
        operator,
        max_states=max_states,
        chunk_size=chunk_size,
        compute_eigenvectors=compute_eigenvectors,
    )
    matrix = _assemble(plan, max_bytes)
    # Symmetrising inside eigh can overflow finite entries when adding H and H†.
    if compute_eigenvectors:
        values, vectors = jnp.linalg.eigh(matrix, symmetrize_input=False)
        finite = jnp.all(jnp.isfinite(values)) & jnp.all(jnp.isfinite(vectors))
    else:
        values = jnp.linalg.eigvalsh(matrix, symmetrize_input=False)
        finite = jnp.all(jnp.isfinite(values))
    if not jax.device_get(finite):
        raise NeuralqxRuntimeError(
            "Dense diagonalisation returned non-finite eigenpairs."
        )
    return (values, vectors) if compute_eigenvectors else values
