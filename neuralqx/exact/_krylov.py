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


"""Extremal Hermitian eigenpairs from an action with a known norm bound."""

from __future__ import annotations

import numpy as np

from neuralqx.utils.errors import NeuralqxRuntimeError


def _remove(vectors, x):
    """Project a vector off the locked subspace without conjugating a tall matrix."""
    if not vectors.shape[1]:
        return x
    return x - vectors @ (vectors.T @ x.conj()).conj()


def lowest(action, k, *, tol, maxiter, seed):
    """Solve for the k lowest levels of a Hermitian action with norm at most one.

    ARPACK can initialise the search with the image of its starting vector.
    A singular input then loses the component in the kernel. Search instead
    for the largest eigenvalues of 2I - H, whose spectrum lies in [1, 3].
    Locked vectors are mapped to zero. A new random start in the complement
    for each root can recover multiple directions within a degenerate level.
    """
    from scipy.sparse.linalg import ArpackError
    from scipy.sparse.linalg import LinearOperator
    from scipy.sparse.linalg import eigsh

    n = action.shape[0]
    rng = np.random.default_rng(seed)
    q = np.empty((n, k), dtype=action.dtype, order="F")
    for i in range(k):
        locked = q[:, :i]

        def shifted(x, locked=locked):
            x = _remove(locked, x)
            return _remove(locked, 2 * x - action.matvec(x))

        op = LinearOperator((n, n), matvec=shifted, dtype=q.dtype)
        v0 = rng.standard_normal(n)
        if q.dtype.kind == "c":
            v0 = v0 + 1j * rng.standard_normal(n)
        try:
            _, column = eigsh(
                op, k=1, which="LA", v0=_remove(locked, v0), tol=tol, maxiter=maxiter
            )
        except ArpackError as exc:
            raise NeuralqxRuntimeError(
                f"ARPACK could not resolve eigenpair {i + 1} of {k}. "
                "Try increasing maxiter or using a dense solve for small spaces."
            ) from exc
        # Reorthogonalise before locking, including for a repeated eigenvalue.
        v = _remove(locked, _remove(locked, column[:, 0]))
        norm = np.linalg.norm(v)
        if not np.isfinite(norm) or norm < 0.5:
            raise NeuralqxRuntimeError(
                "The eigensolver lost an independent eigenvector."
            )
        q[:, i] = v / norm

    # A Rayleigh-Ritz step in the original action avoids subtracting two
    # large, nearly equal numbers when recovering an eigenvalue close to zero.
    aq = action.matmat(q)
    small = q.conj().T @ aq
    values, rotation = np.linalg.eigh((small + small.conj().T) / 2)
    vectors = q @ rotation
    errors = np.linalg.norm(aq @ rotation - vectors * values, axis=0)
    if not np.all(errors <= max(1024 * np.finfo(values.dtype).eps, 16 * tol)):
        raise NeuralqxRuntimeError("Sparse eigenpairs failed the residual tolerance.")
    return values, vectors
