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


"""Dense direct solvers for small SR/QGT systems."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp
import jax.scipy as jsp

import jax

from ._api import dense_matrix
from ._api import flatten_rhs
from ._api import solver_with_kwargs


@solver_with_kwargs
def solve(operator: Any, rhs: Any, *, assume_a: str = "pos", x0: Any | None = None):
    """Solve a dense linear system with ``jax.scipy.linalg.solve``."""
    del x0
    if isinstance(operator, jax.Array):
        return _solve_array_kernel(operator, rhs, assume_a=assume_a), {
            "method": "solve"
        }
    return _solve_operator_kernel(operator, rhs, assume_a=assume_a), {"method": "solve"}


@partial(jax.jit, static_argnames=("assume_a",))
def _solve_array_kernel(matrix: Any, rhs: Any, *, assume_a: str) -> Any:
    vector, unravel = flatten_rhs(rhs)
    solution = jsp.linalg.solve(matrix, vector, assume_a=assume_a)
    return unravel(solution)


@partial(jax.jit, static_argnames=("assume_a",))
def _solve_operator_kernel(operator: Any, rhs: Any, *, assume_a: str) -> Any:
    matrix = dense_matrix(operator)
    vector, unravel = flatten_rhs(rhs)
    solution = jsp.linalg.solve(matrix, vector, assume_a=assume_a)
    return unravel(solution)


@solver_with_kwargs
def cholesky(operator: Any, rhs: Any, *, lower: bool = False, x0: Any | None = None):
    """Solve a positive-definite dense system by Cholesky factorisation."""
    del x0
    if isinstance(operator, jax.Array):
        return _cholesky_array_kernel(operator, rhs, lower=lower), {
            "method": "cholesky"
        }
    return _cholesky_operator_kernel(operator, rhs, lower=lower), {"method": "cholesky"}


@partial(jax.jit, static_argnames=("lower",))
def _cholesky_array_kernel(matrix: Any, rhs: Any, *, lower: bool) -> Any:
    vector, unravel = flatten_rhs(rhs)
    factor = jsp.linalg.cho_factor(matrix, lower=lower)
    solution = jsp.linalg.cho_solve(factor, vector)
    return unravel(solution)


@partial(jax.jit, static_argnames=("lower",))
def _cholesky_operator_kernel(operator: Any, rhs: Any, *, lower: bool) -> Any:
    matrix = dense_matrix(operator)
    vector, unravel = flatten_rhs(rhs)
    factor = jsp.linalg.cho_factor(matrix, lower=lower)
    solution = jsp.linalg.cho_solve(factor, vector)
    return unravel(solution)


@solver_with_kwargs
def pinv(operator: Any, rhs: Any, *, rtol: float = 1e-12, x0: Any | None = None):
    """Solve with a Hermitian pseudo-inverse."""
    del x0
    if isinstance(operator, jax.Array):
        return _pinv_array_kernel(operator, rhs, rtol=rtol), {"method": "pinv"}
    return _pinv_operator_kernel(operator, rhs, rtol=rtol), {"method": "pinv"}


@jax.jit
def _pinv_array_kernel(matrix: Any, rhs: Any, *, rtol: float) -> Any:
    vector, unravel = flatten_rhs(rhs)
    inverse = jnp.linalg.pinv(matrix, rtol=rtol, hermitian=True)
    return unravel(inverse @ vector)


@jax.jit
def _pinv_operator_kernel(operator: Any, rhs: Any, *, rtol: float) -> Any:
    matrix = dense_matrix(operator)
    vector, unravel = flatten_rhs(rhs)
    inverse = jnp.linalg.pinv(matrix, rtol=rtol, hermitian=True)
    return unravel(inverse @ vector)


@solver_with_kwargs
def pinv_smooth(
    operator: Any,
    rhs: Any,
    *,
    rtol: float = 1e-12,
    rtol_smooth: float = 1e-12,
    x0: Any | None = None,
    return_eigvals: bool = False,
    psd: bool | None = None,
):
    """Solve a Hermitian system using a smoothly filtered eigendecomposition.

    Args:
        operator: Square JAX array or an operator with a dense representation.
        rhs: Right-hand side as a vector or parameter pytree.
        rtol: Relative hard cutoff. The PSD filter floors this at the
            machine epsilon of the eigenvalues.
        rtol_smooth: Relative scale of the sixth-order smooth filter.
            Zero disables smoothing.
        x0: Accepted for compatibility with iterative solvers and ignored.
        return_eigvals: Include the ascending spectrum in the diagnostics.
        psd: By default built-in quantum geometric tensors use the positive
            semidefinite filter. Set this to True for a materialized metric,
            or False to invert both signs of a general Hermitian operator.

    Returns:
        A solution with the structure of ``rhs`` and spectral diagnostics.
        For PSD systems the condition number covers the retained spectrum.
        For general Hermitian systems it covers all nonzero magnitudes.
        An empty retained spectrum has infinite PSD condition number.
    """
    del x0
    if psd is None:
        # A plain array no longer identifies the mathematical role of a metric.
        from .._qgt_solve import _RealCoordinateQGT

        psd = isinstance(operator, _RealCoordinateQGT)
    solution, info = _pinv_smooth_kernel(
        operator,
        rhs,
        rtol=rtol,
        rtol_smooth=rtol_smooth,
        return_eigvals=return_eigvals,
        psd=psd,
    )
    return solution, {"method": "pinv_smooth"} | info


@partial(jax.jit, static_argnames=("return_eigvals", "psd"))
def _pinv_smooth_kernel(operator, rhs, *, rtol, rtol_smooth, return_eigvals, psd):
    vector, unravel = flatten_rhs(rhs)
    evals, evecs = jnp.linalg.eigh(dense_matrix(operator))
    # eigh sorts its output. A negative mode must never set the scale of
    # a positive metric, even when it dominates the entire spectrum.
    dtype = evals.dtype
    rtol = jnp.asarray(rtol, dtype)
    if psd:
        scale = jnp.maximum(evals[-1], 0)
        magnitudes = evals
        rtol = jnp.maximum(rtol, jnp.finfo(dtype).eps)
    else:
        scale = jnp.maximum(-evals[0], evals[-1])
        magnitudes = jnp.abs(evals)
    keep = (magnitudes > 0) & (magnitudes > rtol * scale)
    # Mask before division. With both thresholds disabled, a zero
    # eigenvalue must still never produce an intermediate 0/0 or 1/0.
    safe = jnp.where(keep, evals, 1)
    width = jnp.abs(jnp.asarray(rtol_smooth, dtype)) * scale
    # Evaluate lambda^5 / (lambda^6 + width^6) in units of the larger
    # magnitude. Raising width / lambda directly to the sixth power can
    # overflow in float32 even when the answer is representable.
    unit = jnp.maximum(jnp.abs(safe), width)
    ratio = jnp.minimum(jnp.abs(safe), width) / unit
    numerator = jnp.where(jnp.abs(safe) < width, ratio**5, 1)
    filtered = (numerator / (1 + ratio**6)) / unit
    inv = jnp.where(keep, jnp.copysign(filtered, safe), 0)
    solution = evecs @ (inv * (jnp.conjugate(evecs).T @ vector))
    # A failed eigensolve must remain visible to nan_fallback.
    finite = jnp.isfinite(evals[0]) & jnp.isfinite(evals[-1])
    solution = jnp.where(finite, solution, jnp.nan)
    active = keep if psd else magnitudes > 0
    smallest = jnp.min(jnp.where(active, magnitudes, jnp.inf))
    info = {
        "eval_min": evals[0],
        "eval_max": evals[-1],
        "rank": jnp.sum(keep),
        "cond_number": jnp.where(jnp.isfinite(smallest), scale / smallest, jnp.inf),
    }
    if return_eigvals:
        info["evals"] = evals
    return unravel(solution), info


__all__ = ["cholesky", "pinv", "pinv_smooth", "solve"]
