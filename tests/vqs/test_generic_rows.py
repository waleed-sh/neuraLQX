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


"""Exercise host-dispatched row operators and combinations with compiled kernels."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import DiscreteOperator
from neuralqx.sampler import MetropolisLocal
from neuralqx.utils.struct import field
from neuralqx.vqs import VariationalState
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import levels

from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


class UserRows(DiscreteOperator):
    matrix: object
    diagonal: bool = field(static=True, default=False)
    dtype = property(lambda self: self.matrix.dtype)
    max_conn_size = property(lambda self: 1 if self.diagonal else self.matrix.shape[1])
    is_diagonal = property(lambda self: self.diagonal)
    is_hermitian = property(lambda self: self.diagonal)
    adjoint = property(lambda self: self.replace(matrix=self.matrix.conj().T))

    def get_conn_padded(self, x, **kwargs):
        i = x[..., 0]
        if self.diagonal:
            return x[..., None, :], self.matrix[i, i][..., None]
        return (
            jnp.broadcast_to(jnp.arange(3, dtype=x.dtype)[:, None], (*i.shape, 3, 1)),
            self.matrix[i],
        )


@pytest.mark.parametrize(
    "kind", ["diagonals", "host-mixed", "native-and-host", "real-biadjoint"]
)
def test_generic_row_protocol_preserves_whole_matrices_across_fallbacks(kind):
    v, (a, _, _), p, labels = state_and_batch(chains=2)
    d = np.diag([2.0, -0.3, 1.1])
    diagonal = UserRows(a.hilbert, jnp.asarray(d), True)
    if kind == "diagonals":
        op = (diagonal, diagonal)
        matrix = 2 * d
    elif kind == "host-mixed":
        op = (diagonal, UserRows(a.hilbert, jnp.asarray(B)))
        matrix = d + B
    elif kind == "native-and-host":
        op = (diagonal, a, UserRows(a.hilbert, jnp.asarray(C)))
        matrix = d + A + C
    else:
        matrix = np.array([[0.5, 1, 0], [0, 0.3, -1], [0, 2, 1.5]])
        op = UserRows(a.hilbert, jnp.asarray(matrix))
    psi = wave(p)
    local = (matrix @ psi) / psi
    np.testing.assert_allclose(v.local_estimators(op).data, local[labels], atol=2e-6)
    energy = np.vdot(psi, matrix @ psi) / np.vdot(psi, psi)
    stats, g = v.expect_and_grad(op, use_covariance=False)
    np.testing.assert_allclose(stats.mean, energy, atol=2e-6)

    def objective(t):
        psi = wave(dict(p, field=p["field"] + t))
        return np.vdot(psi, matrix @ psi) / np.vdot(psi, psi)

    np.testing.assert_allclose(
        g["field"], (objective(2e-5) - objective(-2e-5)) / 4e-5, atol=3e-6
    )


def test_real_antisymmetric_action_has_zero_energy_and_derivative_at_every_real_wavefunction():
    h = levels()
    matrix = np.array([[0, 3, 0.5], [-3, 0, -0.75], [-0.5, 0.75, 0]])
    op = UserRows(h, jnp.asarray(matrix))
    for counts in ([1, 2, 3], [3, 1, 2]):
        v = VariationalState(
            MetropolisLocal(h, n_chains=1),
            apply_fn=lambda p, x: p[x[..., 0]],
            parameters=jnp.asarray(np.log(counts) / 2),
            n_samples=sum(counts),
            seed=14,
        )
        v.samples = jnp.asarray(
            np.repeat(np.arange(3, dtype=np.int32), counts)[None, :, None]
        )
        assert np.any(abs(v.local_estimators(op).data) > 0.1)
        stats, gradient = v.expect_and_grad(op)
        np.testing.assert_allclose(stats.mean, 0, atol=2e-6)
        np.testing.assert_allclose(gradient, np.zeros(3), atol=2e-6)
