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


"""Finite four-spin reference for tensor collectives during operator dispatch."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import SumOfSquares
from neuralqx.operator import VertexSum
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.physics import PauliTerm
from tests.nn.reference import basis
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.samplers.reference import levels

from .expectations import assert_owned
from .expectations import directional_derivative


class TwoFlips(ComputationalOperator):
    @property
    def is_hermitian(self):
        return False

    @property
    def max_conn_size(self):
        return 2

    @property
    def dtype(self):
        return jnp.complex64

    def _get_conn_padded_kernel(self, x):
        targets = jnp.stack((x.at[0].set(1 - x[0]), x.at[1].set(1 - x[1])))
        weights = jnp.array(
            [0.8 - 0.3 * x[2] + 0.2j, -0.4j * (1 - 2 * x[1])], self.dtype
        )
        return targets, weights


class DiagonalSpin(PauliTerm):
    @property
    def is_diagonal(self):
        return True


def check_tensor_estimator(squared, stream, power):
    rows = basis(4)
    h = levels(2, 4)
    parents = (
        TwoFlips(h),
        PauliTerm(h, site=0, axis="X"),
        PauliTerm(h, site=1, axis="X"),
        PauliTerm(h, site=3, axis="X"),
        DiagonalSpin(h, site=2, axis="Z"),
    )
    eye = np.eye(len(rows))
    flips = [eye[np.arange(len(rows)) ^ mask] for mask in (8, 4, 1)]
    pair = np.diag(0.8 - 0.3 * rows[:, 2] + 0.2j) @ flips[0]
    pair += np.diag(-0.4j * (1 - 2 * rows[:, 1])) @ flips[1]
    matrices = (pair, *flips, np.diag(1 - 2 * rows[:, 2]))
    coefficients = (0.6 - 0.3j, -1.2, 0.0, 0.57, 0.83)
    op = (
        SumOfSquares(parents)
        if squared
        else VertexSum(
            parents, coefficients=coefficients, vertices=tuple(range(len(parents)))
        )
    )
    model = make_model("jastrow")
    p = parameters(model)
    direction = directions(p, seed=64)
    n = jax.device_count()
    v = VariationalState(
        MetropolisLocal(h, n_chains=n, machine_pow=power),
        model,
        n_samples=n * 9,
        seed=97,
    )
    labels = ((np.arange(n * 9) * 7 + np.arange(n * 9) // 5) % len(rows)).reshape(n, 9)
    v.samples = place_sample_batch(jnp.asarray(rows[labels]))

    def local(q):
        logs = evaluate("jastrow", q, rows)
        psi = np.exp(logs)
        actions = np.stack([(m @ psi / psi)[labels] for m in matrices])
        values = (
            (abs(actions) ** 2).sum(0)
            if squared
            else np.einsum("i,ijk->jk", coefficients, actions)
        )
        return values, logs.real[labels]

    expected, anchor = local(p)
    opts = dict(
        operator_streaming=stream,
        operator_streaming_chunk_size=3,
        chunk_size=5 if stream else None,
    )
    assert_owned(v.local_estimators(op, **opts).data, expected, atol=1e-5)
    stats, gradient = v.expect_and_grad(op, use_covariance=False, **opts)
    np.testing.assert_allclose(stats.mean, expected.mean(), atol=1e-5)

    def energy(step):
        values, logs = local(shifted(p, direction, step))
        # Tilt the observed histogram by the sampling law at the perturbed
        # parameters. This includes the score and the direct local derivative.
        weights = np.exp(power * (logs - anchor))
        return (weights * values).sum().real / weights.sum()

    numeric = (energy(2e-4) - energy(-2e-4)) / 4e-4
    np.testing.assert_allclose(
        directional_derivative(gradient, direction, False),
        numeric,
        atol=2e-5,
        rtol=3e-4,
    )
