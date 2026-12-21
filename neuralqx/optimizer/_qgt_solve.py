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


"""Solve non-holomorphic quantum metrics in their real parameter coordinates."""

from typing import Any

from jax.flatten_util import ravel_pytree

import jax
from neuralqx.jax.differentiation import split_tree_to_real
from neuralqx.jax.tree import tree_any_complex

from .linear_operator import DenseLinearOperator
from .linear_operator import LinearOperator
from .solver import auto
from .solver import cg
from .solver import cholesky
from .solver import gmres
from .solver import pinv
from .solver import pinv_smooth
from .solver import solve
from .solver._api import solver_base
from .solver._api import solver_config
from .solver.iterative import _compiled_matvec


def _vector_to_coordinates(vector: Any, parameters: Any, mode: str):
    if mode == "holomorphic" or not tree_any_complex(parameters):
        return ravel_pytree(vector)
    coordinates, reassemble = split_tree_to_real(vector)
    flat, unravel = ravel_pytree(coordinates)
    return flat, lambda value: reassemble(unravel(value))


def _precondition_coordinates(preconditioner, reference, vector):
    """Call a user's tree preconditioner and return the real Krylov direction."""
    _, reassemble = _vector_to_coordinates(reference, reference, "complex")
    flat, _ = _vector_to_coordinates(
        preconditioner(reassemble(vector)), reference, "complex"
    )
    return flat


class _RealCoordinateQGT(LinearOperator):
    """Preserve the parameter tree at the boundary of real-coordinate solvers."""

    def _prepare_operator(self, *, dense):
        """Return the operator to reuse for the duration of a solve."""
        return self

    def _solve(self, solve_fn, rhs, *, x0=None, **kwargs):
        base = solver_base(solve_fn)
        options = solver_config(solve_fn) | kwargs
        dense = base in (solve, cholesky, pinv, pinv_smooth)
        inner = solve_fn
        if base is auto:
            dense = self.n_parameters <= int(options.get("dense_threshold", 2048))
            inner = options.get("iterative_solver", cg)
        operator = self._prepare_operator(dense=dense)
        if (
            self.mode == "holomorphic"
            or not tree_any_complex(self.parameters)
            or (not dense and solver_base(inner) not in (cg, gmres))
        ):
            return LinearOperator._solve(operator, solve_fn, rhs, x0=x0, **kwargs)

        # The metric acts on Re(z) and Im(z) independently. A complex Krylov
        # coefficient can promote real leaves or mix these two directions.
        # Use the same real basis for the force, initial guess, and matvec.
        vector, reassemble = _vector_to_coordinates(rhs, self.parameters, self.mode)
        initial = x0 if x0 is not None else options.get("x0")
        if initial is not None:
            kwargs["x0"], _ = _vector_to_coordinates(
                initial, self.parameters, self.mode
            )

        if not dense:
            inner_options = (
                solver_config(inner)
                | dict(options.get("iterative_kwargs") or {})
                | options
            )
            preconditioner = inner_options.get("M")
            if callable(preconditioner) and not isinstance(
                preconditioner, DenseLinearOperator
            ):
                kwargs["M"] = jax.tree_util.Partial(
                    _precondition_coordinates, _compiled_matvec(preconditioner), rhs
                )

        # Built-in direct solvers materialize inside their compiled kernel.
        # Passing the QGT preserves PSD dispatch even for configured auto solvers.
        solution, info = solve_fn(operator, vector, **kwargs)
        return reassemble(solution), info
