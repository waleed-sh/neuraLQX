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


"""Check convergence to the exact finite-penalty optimum of a two-level system."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from neuralqx.driver import MultiVMCDriver
from neuralqx.driver import fidelity_expect_and_grad_joint
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from .reference import table_log


@pytest.mark.jaxjit
@pytest.mark.parametrize("strength", [0.8, 2.0])
def test_two_states_reach_the_analytic_penalized_spectral_minimum(strength):
    h = levels(2)
    op = MatrixRows(h, jnp.diag(jnp.array([0.0, 1.0])), hermitian=True)
    # Opposite phases allow the rays to separate while lowering both energies.
    states = []
    for i, phase in enumerate((0.0, np.pi)):
        params = np.array([-0.35, 0.29 + 1j * phase])[:, None]
        sampler = MetropolisLocal(
            h, n_chains=1, importance_sampling=ImportanceSampling(adaptive=False)
        )
        states.append(
            VariationalState(
                sampler,
                apply_fn=table_log,
                parameters={"table": jnp.asarray(params)},
                seed=10 + i,
                n_samples=4,
            )
        )
    driver = MultiVMCDriver(
        op, optax.sgd(0.2), variational_states=states, orthogonality_strength=strength
    )
    x, y = np.indices((2, 2))

    def quadrature():
        for state, labels in zip(states, (x, y), strict=True):
            batch = jnp.asarray(labels, dtype=jnp.int32).reshape(1, 4, 1)
            state.set_samples(batch, log_density=jnp.zeros((1, 4)))

    for _ in range(60):
        quadrature()
        _, update = driver.compute_loss_and_update()
        driver.update_parameters(update)
    quadrature()
    energies, updates = driver.compute_loss_and_update()
    overlap, _ = fidelity_expect_and_grad_joint(*states)
    # At amplitude overlap s, the smallest energy sum is 1-s. Minimizing
    # 1-s + strength*s**2 puts s at 1/(2*strength) for these strengths.
    s = 1 / (2 * strength)
    np.testing.assert_allclose(overlap.mean, s**2, atol=6e-4)
    np.testing.assert_allclose(energies.mean, 1 - s, atol=5e-4)
    np.testing.assert_allclose(
        energies.mean + strength * overlap.mean, 1 - 1 / (4 * strength), atol=3e-6
    )
    for update in updates:
        np.testing.assert_allclose(update["table"], 0, atol=5e-4)
