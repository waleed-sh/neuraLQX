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


"""Sparse CPU diagonalisation from bounded JAX connection batches."""

from __future__ import annotations

from numbers import Real
from operator import index

import numpy as np

import jax
from neuralqx.operator import DiscreteOperator
from neuralqx.utils.errors import NeuralqxMemoryError
from neuralqx.utils.errors import NeuralqxRuntimeError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError

from ._common import BasisPlan
from ._common import hermitian_tolerance
from ._common import positive_int
from ._common import prepare
from ._krylov import lowest


def _assemble(plan: BasisPlan, k: int, max_bytes: int):
    """Transfer each chunk once, combine repeated entries and check the action."""
    from scipy import sparse

    n = plan.size
    dtype = np.dtype(np.complex128 if plan.dtype.kind == "c" else np.float64)
    # Bound one padded batch and the persistent Krylov and Ritz work arrays.
    # Only charge the stored matrix for entries surviving cancellation.
    workspace = (
        plan.row_bytes * plan.chunk_size + n * (6 * k + min(20, n) + 8) * dtype.itemsize
    )
    if workspace > max_bytes:
        raise NeuralqxMemoryError("Sparse row and solver storage exceeds max_bytes.")
    pieces = []
    for _, columns, values, valid in plan.blocks():
        columns, values, valid = jax.device_get((columns, values, valid))
        if not valid:
            raise NeuralqxValueError(
                "Operator rows contain invalid basis states or non-finite matrix elements."
            )
        count, width = columns.shape
        indptr = np.arange(count + 1, dtype=np.int64) * width
        block = sparse.csr_matrix(
            (values.astype(dtype).ravel(), columns.ravel().copy(), indptr),
            shape=(count, n),
        )
        block.sum_duplicates()
        block.eliminate_zeros()
        block.prune()
        workspace += 3 * (
            block.data.nbytes + block.indices.nbytes + block.indptr.nbytes
        )
        if workspace > max_bytes:
            raise NeuralqxMemoryError("Stored sparse entries exceed max_bytes.")
        pieces.append(block)
    matrix = sparse.vstack(pieces, format="csr")
    pieces.clear()
    scale = np.max(np.abs(matrix.data), initial=0.0)
    if not np.isfinite(scale):
        raise NeuralqxValueError("Coalesced matrix elements must be finite.")
    difference = matrix - matrix.getH()
    defect = np.max(np.abs(difference.data), initial=0.0)
    if defect > hermitian_tolerance(plan.dtype) * scale:
        raise NeuralqxValueError("The assembled operator matrix must be Hermitian.")
    if defect:
        # Match the lower-triangle convention of the dense eigensolver.
        lower = sparse.tril(matrix, k=-1, format="csr")
        matrix = (
            lower + lower.getH() + sparse.diags(matrix.diagonal().real, format="csr")
        )
    return matrix


def _solve(matrix, k, *, compute_eigenvectors, tol, maxiter, seed):
    from scipy.sparse.linalg import aslinearoperator

    n = matrix.shape[0]
    diagonal = matrix.diagonal().real
    if matrix.nnz == np.count_nonzero(diagonal):
        indices = np.argsort(diagonal, kind="stable")[:k]
        values = diagonal[indices]
        if not compute_eigenvectors:
            return values
        vectors = np.zeros((n, k), dtype=matrix.dtype)
        vectors[indices, np.arange(k)] = 1
        return values, vectors

    if n <= 2 or k == n:
        # ARPACK cannot return the full basis or solve a complex 2 by 2 input.
        values, vectors = np.linalg.eigh(matrix.toarray())
        values, vectors = values[:k], vectors[:, :k]
    else:
        # Separate scaling by a matrix element and a dimensionless row sum
        # keeps the norm bound finite even near the limits of double precision.
        scale = np.max(np.abs(matrix.data))
        matrix.data.real /= scale
        if matrix.dtype.kind == "c":
            matrix.data.imag /= scale
        bound = np.max(np.asarray(abs(matrix).sum(axis=1)))
        matrix.data /= bound
        values, vectors = lowest(
            aslinearoperator(matrix), k, tol=tol, maxiter=maxiter, seed=seed
        )
        values = (values * bound) * scale
    if not (np.all(np.isfinite(values)) and np.all(np.isfinite(vectors))):
        raise NeuralqxRuntimeError(
            "Sparse diagonalisation returned non-finite eigenpairs."
        )
    return (values, vectors) if compute_eigenvectors else values


def lanczos_ed(
    operator: DiscreteOperator,
    *,
    k: int = 1,
    compute_eigenvectors: bool = False,
    tol: float = 0.0,
    maxiter: int | None = None,
    seed: int = 0,
    max_states: int = 1_000_000,
    max_bytes: int = 1 << 30,
    chunk_size: int = 1024,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    r"""Compute the lowest k eigenpairs of a discrete Hermitian operator.

    The solver evaluates bounded batches of matrix rows in JAX and transfers
    each batch to the host once. It combines repeated entries into a SciPy
    CSR matrix and checks Hermiticity. All iterative work happens on the CPU
    in double precision. This cannot recover precision lost when constructing
    the operator. Enable JAX x64 before construction for small spectral gaps.

    Each search uses a shifted action to retain zero modes and projects out
    previously found vectors. SciPy uses Lanczos for real symmetric actions
    and Arnoldi for complex Hermitian actions. Diagonal matrices are sorted
    directly. A request for the entire spectrum or a matrix of dimension at
    most two uses a dense solve if the matrix has off-diagonal entries.

    Args:
        operator: Discrete operator on an indexable Hilbert space.
        k: Number of lowest eigenvalues, counting multiplicity. Request only
            a few levels for large systems. Each additional level requires
            another search and storage for the preceding eigenvectors.
        compute_eigenvectors: Return eigenvectors alongside the eigenvalues.
        tol: Relative ARPACK tolerance for the shifted, scaled action.
            Zero selects machine precision. This is not a relative error
            guarantee for an eigenvalue near zero.
        maxiter: Maximum number of ARPACK iterations per eigenpair. By
            default SciPy selects the limit.
        seed: Nonnegative integer seed for the independent starting vectors.
        max_states: Upper bound on the size of the physical basis.
        max_bytes: Estimated storage limit in bytes for matrix entries, a
            row batch and solver arrays. Allow additional memory for operator
            kernels, temporary sparse arrays and backend workspace.
        chunk_size: Maximum number of matrix rows per JAX batch.

    Returns:
        A NumPy array of eigenvalues in ascending algebraic order or
        `(values, vectors)`. The columns of `vectors` are orthonormal in
        the basis order of `operator.hilbert.all_states()`. A selection
        ending inside a degenerate level need not span that whole level.

    Raises:
        TypeError: An argument has an unsupported type.
        ValueError: A size or tolerance is invalid, the basis cannot be
            indexed or the matrix is not finite and Hermitian.
        MemoryError: Estimated memory use exceeds `max_bytes`.
        RuntimeError: An eigenpair could not be resolved to working accuracy.

    Examples:
        Compute the lowest levels of a charge squared on one edge.

        ```python
        import neuralqx as nqx
        from neuralqx.operator.prebuilt.wcl import NumberOperator

        graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
        space = nqx.hilbert.U1Hilbert(graph, cutoff=3)
        charge = NumberOperator(space, edge=0)
        levels = nqx.exact.lanczos_ed(charge @ charge, k=3)
        ```
    """
    plan = prepare(
        operator,
        max_states=max_states,
        chunk_size=chunk_size,
        compute_eigenvectors=compute_eigenvectors,
    )
    k = positive_int(k, "k")
    if k > plan.size:
        raise NeuralqxValueError(
            f"k cannot exceed the Hilbert space dimension {plan.size}."
        )
    if isinstance(tol, bool) or not isinstance(tol, Real):
        raise NeuralqxTypeError("tol must be a real number.")
    if not 0 <= tol < 1:
        raise NeuralqxValueError("tol must be finite and in [0, 1).")
    if isinstance(seed, (bool, np.bool_)):
        raise NeuralqxTypeError("seed must be an integer.")
    try:
        seed = index(seed)
    except TypeError as error:
        raise NeuralqxTypeError("seed must be an integer.") from error
    if seed < 0:
        raise NeuralqxValueError("seed must be nonnegative.")
    if maxiter is not None:
        maxiter = positive_int(maxiter, "maxiter")
    matrix = _assemble(plan, k, positive_int(max_bytes, "max_bytes"))
    return _solve(
        matrix,
        k,
        compute_eigenvectors=compute_eigenvectors,
        tol=float(tol),
        maxiter=maxiter,
        seed=seed,
    )
