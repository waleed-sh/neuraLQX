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


"""Volume actions used while compiling covariant Hamiltonian amplitudes."""

from dataclasses import dataclass
from functools import partial

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.utils.errors import NeuralqxArithmeticError
from neuralqx.utils.errors import NeuralqxValueError

from ._quadrature import _sparse_action
from ._quadrature import _srq_residual_limit
from ._quadrature import _validate_srq
from ._quadrature import srq_action
from ._recoupling import spectral_volume


@dataclass(frozen=True)
class VolumeEvaluation:
    """Choose and validate the volume action used inside a holonomy insertion."""

    method: str = "spectral"
    order: int = 96
    step: float = 0.75
    rtol: float = 1e-12
    maxiter: int = 256
    spectral_max_dimension: int = 64

    def __post_init__(self):
        if self.method not in ("auto", "spectral", "srq"):
            raise NeuralqxValueError("volume_method must be auto, spectral, or srq.")
        if (
            isinstance(self.spectral_max_dimension, bool)
            or not isinstance(self.spectral_max_dimension, int)
            or self.spectral_max_dimension < 0
        ):
            raise NeuralqxValueError(
                "spectral_max_dimension must be a nonnegative integer."
            )
        _validate_srq(self.order, self.step, self.rtol, self.maxiter)

    def apply(self, q, vectors):
        """Apply V to columns without materializing V for the SRQ backend.

        Power-of-two padding shares JAX executables between nearby local
        sectors. The host checks the true shifted-system residuals before
        storing the block. The finite quadrature has a separate truncation error.
        """
        if self.method == "spectral" or (
            self.method == "auto" and q.shape[0] <= self.spectral_max_dimension
        ):
            return spectral_volume(q) @ vectors
        if q.nnz == 0 or not vectors.size:
            return np.zeros_like(vectors)
        q = q.tocoo()
        n, columns = vectors.shape
        n_pad = 1 << (n - 1).bit_length()
        entries_pad = 1 << (q.nnz - 1).bit_length()
        columns_pad = 1 << (columns - 1).bit_length()
        rows = np.pad(q.row, (0, entries_pad - q.nnz))
        cols = np.pad(q.col, (0, entries_pad - q.nnz))
        values = np.pad(q.data, (0, entries_pad - q.nnz))
        rhs = np.pad(vectors, ((0, n_pad - n), (0, columns_pad - columns)))
        bound = float(np.asarray(abs(q).sum(axis=1)).max())
        action, residual = _compiled_srq(
            jnp.asarray(rows),
            jnp.asarray(cols),
            jnp.asarray(values),
            jnp.asarray(rhs),
            jnp.asarray(bound),
            settings=self,
        )
        error = float(residual)
        if not np.isfinite(error) or error > _srq_residual_limit(
            self.rtol, residual.dtype
        ):
            raise NeuralqxArithmeticError(
                f"Hamiltonian SRQ shifted solve failed (relative residual {error:.3g}); "
                "increase srq_maxiter or revise the requested tolerance."
            )
        action = np.asarray(action)[:n, :columns]
        if not np.isfinite(action).all():
            raise NeuralqxArithmeticError(
                "Hamiltonian SRQ volume action is non-finite."
            )
        if np.max(np.abs(action.imag), initial=0) > 1e-10 * max(1, np.max(abs(action))):
            raise NeuralqxArithmeticError(
                "Hamiltonian SRQ volume action lost its real basis symmetry."
            )
        return action.real


DEFAULT_VOLUME_EVALUATION = VolumeEvaluation()


@partial(jax.jit, static_argnames=("settings",))
def _compiled_srq(rows, columns, values, vectors, bound, *, settings):
    def apply_q(vector):
        return _sparse_action(rows, columns, values, vector)

    def apply(vector):
        action, residuals = srq_action(
            apply_q,
            vector,
            bound,
            order=settings.order,
            step=settings.step,
            rtol=settings.rtol,
            maxiter=settings.maxiter,
        )
        return action, jnp.max(residuals)

    actions, residuals = jax.lax.map(apply, vectors.T)
    return actions.T, jnp.max(residuals)
