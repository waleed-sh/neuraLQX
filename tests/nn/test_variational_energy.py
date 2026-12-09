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


"""The variational principle and real-parameter derivatives of a finite spin Hamiltonian."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from neuralqx.nn.projectors import NonVacuum
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.samplers.reference import levels

from .physics import spin_hamiltonian
from .reference import MODELS
from .reference import basis
from .reference import coordinate_gradient
from .reference import evaluate
from .reference import make_model
from .reference import parameters


@pytest.mark.integration
@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("projected", [False, True])
def test_one_exact_optimization_step_decreases_the_measured_energy(kind, projected):
    h = levels(2, 4)
    op, H = spin_hamiltonian(h)
    rows = basis(4)
    model = make_model(kind)
    p = parameters(model)
    if projected:
        model = NonVacuum()(model)

    def energy(values):
        psi = np.exp(evaluate(kind, values, rows))
        if projected:
            psi[0] = 0
        return float((np.vdot(psi, H @ psi) / np.vdot(psi, psi)).real)

    state = VariationalState(
        MetropolisLocal(
            h,
            n_chains=1,
            importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
        ),
        model,
        n_samples=len(rows),
        seed=71,
    )

    def grid():
        state.set_samples(
            jnp.asarray(rows[None]), log_density=jnp.zeros((1, len(rows)))
        )

    grid()
    before, grad = state.expect_and_grad(op)
    np.testing.assert_allclose(before.mean, energy(p), atol=6e-6)
    numeric = coordinate_gradient(energy, p)
    raw = nnx.to_pure_dict(grad)
    if projected:
        raw = raw["model"]
    for measured, expected in zip(
        jax.tree.leaves(raw), jax.tree.leaves(numeric), strict=True
    ):
        np.testing.assert_allclose(measured, expected, atol=2e-6, rtol=6e-4)
    state.parameters = jax.tree.map(lambda w, g: w - 0.01 * g, state.parameters, grad)
    grid()
    after = state.expect(op)
    updated = jax.tree.map(lambda w, g: w - 0.01 * g, p, numeric)
    np.testing.assert_allclose(after.mean, energy(updated), atol=6e-6)
    assert np.linalg.eigvalsh(H)[0] - 1e-6 <= after.mean.real < before.mean.real
