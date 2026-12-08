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


"""Matrix-free iterative solvers."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.scipy as jsp
import numpy as np

import jax

from ..linear_operator import LinearOperator
from ._api import solver_with_kwargs


@solver_with_kwargs
def cg(
    operator: Any,
    rhs: Any,
    *,
    x0: Any | None = None,
    tol: float = 1e-5,
    atol: float = 0.0,
    maxiter: int | None = None,
    M: Any | None = None,
):
    """Conjugate-gradient solve for Hermitian positive-definite systems."""
    solution, info = _cg_solve(
        _compiled_matvec(operator),
        rhs,
        x0=x0,
        tol=tol,
        atol=atol,
        maxiter=maxiter,
        M=_compiled_matvec(M),
    )
    return solution, {"method": "cg", "info": info}


def _compiled_matvec(operator):
    if callable(operator) and not isinstance(
        operator, (LinearOperator, jax.tree_util.Partial)
    ):
        return jax.tree_util.Partial(operator)
    return operator


@partial(jax.jit, static_argnames=("maxiter",))
def _cg_solve(operator, rhs, *, x0, tol, atol, maxiter, M):
    # Operator arrays are dynamic arguments, rather than constants captured by
    # a fresh callable on every solve. This lets changing SR systems reuse CG's
    # compiled loop and keeps custom_linear_solve tracing off the hot path.
    return jsp.sparse.linalg.cg(
        operator, rhs, x0=x0, tol=tol, atol=atol, maxiter=maxiter, M=M
    )


# Staging the entire solve keeps GMRES's initial device placement inside the
# global computation. Restart sets the Krylov basis shape and solve_method
# selects the algorithm. Matrix values, tolerances and the iteration limit
# can all change without compiling another executable.
_gmres_solve = jax.jit(
    jsp.sparse.linalg.gmres, static_argnames=("restart", "solve_method"), inline=True
)


def _apply_operator(operator, vector):
    return operator(vector) if callable(operator) else operator @ vector


_trace_operator = jax.make_jaxpr(_apply_operator, return_shape=True)


def _needs_gmres_binding(operator, rhs):
    if operator is None or isinstance(operator, (jax.Array, np.ndarray)):
        return False
    if not callable(operator):
        if not hasattr(operator, "__matmul__"):
            raise TypeError(
                "linear operator must be a function, an array or support matrix multiplication"
            )
        shape = getattr(operator, "shape", None)
        if shape is None or len(shape) != 2 or shape[0] != shape[1]:
            raise ValueError(
                f"linear operator must be a square matrix, but has shape: {shape}"
            )
    if jax.tree.structure(operator).node_data() is None:
        return True
    # A registered operator normally declares its coefficients as pytree leaves.
    # A Partial can also capture an array in its function, outside those leaves.
    expression, _ = _trace_operator(operator, rhs)
    return bool(expression.consts)


def _distributed_matvec(operator, rhs):
    def action(vector):
        return _apply_operator(operator, vector)

    closed, output = jax.make_jaxpr(action, return_shape=True)(rhs)

    # A Python closure can capture a matrix whose rows are owned by different
    # processes. Pass its coefficients as array arguments so lowering never
    # needs a complete host copy. Only its traced operations are static.
    expression = closed.jaxpr
    structure = jax.tree.structure(output)

    def apply(constants, vector):
        leaves = jax.core.eval_jaxpr(expression, constants, *jax.tree.leaves(vector))
        return structure.unflatten(leaves)

    return jax.tree_util.Partial(apply, tuple(closed.consts))


@solver_with_kwargs
def gmres(
    operator: Any,
    rhs: Any,
    *,
    x0: Any | None = None,
    tol: float = 1e-5,
    atol: float = 0.0,
    restart: int = 20,
    maxiter: int | None = None,
    M: Any | None = None,
    solve_method: str = "batched",
):
    """GMRES solve for general matrix-free linear systems."""
    kernel = _gmres_solve
    bind_operator = _needs_gmres_binding(operator, rhs)
    bind_preconditioner = _needs_gmres_binding(M, rhs)
    if bind_operator or bind_preconditioner:
        # A Python closure or foreign operator can change coefficients without
        # changing identity. Retain the local eager protocol for such objects.
        if jax.process_count() == 1:
            kernel = jsp.sparse.linalg.gmres
            operator = _compiled_matvec(operator)
        else:
            if bind_operator:
                operator = _distributed_matvec(operator, rhs)
            if bind_preconditioner:
                M = _distributed_matvec(M, rhs)
    solution, info = kernel(
        operator,
        rhs,
        x0=x0,
        tol=tol,
        atol=atol,
        restart=restart,
        maxiter=maxiter,
        M=M,
        solve_method=solve_method,
    )
    return solution, {"method": "gmres", "info": info}


__all__ = ["cg", "gmres"]
