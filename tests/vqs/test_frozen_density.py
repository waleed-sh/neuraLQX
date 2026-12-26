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


"""Self-normalized finite-batch derivatives and equivalent parameterizations."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import PenaltyCost
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import matrices

from .reference import cost
from .reference import inverse

pytestmark = pytest.mark.jaxjit


def split_log(p, x):
    i = x[..., 0]
    return p["real"][i] + 1j * p["imag"][i]


@pytest.mark.parametrize(
    "kind", ["linear", "nonhermitian", "square", "combined", "penalty", "nested"]
)
def test_differentiate_empirical_numerator_and_denominator_at_fixed_proposal(kind):
    a, b, c = matrices()
    z = np.array([0.35 - 0.26j, -0.7 + 0.51j, 0.32 + 0.43j])
    p = {"real": jnp.asarray(z.real), "imag": jnp.asarray(z.imag)}
    state = VariationalState(
        MetropolisLocal(
            a.hilbert,
            n_chains=2,
            importance_sampling=ImportanceSampling(adaptive=False),
        ),
        apply_fn=split_log,
        parameters=p,
        n_samples=6,
        seed=8,
    )
    # A finite draw can omit a basis configuration. Its wave amplitude still
    # contributes via A psi at the rows visited, and its derivative must survive.
    labels = np.array([[1, 0, 0], [1, 1, 0]], np.int32)
    density = np.array([-0.4, 1.3, 0.8])[labels]
    state.set_samples(jnp.asarray(labels[..., None]), log_density=jnp.asarray(density))
    op = {
        "linear": c,
        "nonhermitian": a,
        "square": a.squared(),
        "combined": (a.squared(), 0.5j * b),
        "penalty": cost(c),
        "nested": PenaltyCost(cost(c), -0.4),
    }[kind]

    def objective(w):
        psi = np.exp(w)
        weight = np.exp(-density)
        norm = np.sum(weight * abs(psi[labels]) ** 2)

        def linear(m):
            return np.sum(weight * np.conj(psi[labels]) * (m @ psi)[labels]) / norm

        square = np.sum(weight * abs((A @ psi)[labels]) ** 2) / norm
        return {
            "linear": linear(C).real,
            "nonhermitian": linear(A),
            "square": square,
            "combined": square + 0.5j * linear(B),
            "penalty": inverse(linear(C)),
            "nested": -0.4 * inverse(linear(C)),
        }[kind]

    stats, grads = state.expect_and_grad(op, use_covariance=False)
    expected = objective(z)
    np.testing.assert_allclose(
        stats.mean.real if kind == "linear" else stats.mean, expected, atol=3e-6
    )
    for key, phase in (("real", 1), ("imag", 1j)):
        expected_grad = np.array(
            [
                (objective(z + phase * d) - objective(z - phase * d)) / 4e-5
                for d in np.eye(3) * 2e-5
            ]
        )
        np.testing.assert_allclose(grads[key], expected_grad, atol=1e-5)
