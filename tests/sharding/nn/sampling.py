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


"""Test ordinary Born sampling with the exact local energy of each realized chain."""

import numpy as np

import jax
from neuralqx.nn.projectors import NonVacuum
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.physics import spin_hamiltonian
from tests.nn.reference import basis
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.samplers.reference import levels

from .expectations import assert_owned
from .expectations import directional_derivative
from .expectations import global_values
from .expectations import mode_context


def check_sampler(kind, mode, projected=False):
    with mode_context(mode) as parts:
        sites = max(4, parts) if kind == "jastrow" else 4
        space = levels(2, sites)
        model = make_model(kind, sites=sites, width=max(4, parts))
        p = parameters(model)
        d = directions(p, seed=91)
        rows = basis(sites)
        psi = np.exp(evaluate(kind, p, rows))
        if projected:
            psi[0] = 0
            model = NonVacuum()(model)
        op, H = spin_hamiltonian(space)
        n = jax.device_count()
        v = VariationalState(
            MetropolisLocal(space, n_chains=n, sweep_size=1),
            model,
            n_samples=n * 9,
            seed=97,
        )
        samples, sampler_state = v.sample()
        x = global_values(samples)
        assert np.all((x == 0) | (x == 1))
        labels = x @ (2 ** np.arange(sites - 1, -1, -1))
        assert np.all(abs(psi[labels]) > 0)
        np.testing.assert_array_equal(global_values(sampler_state.sigma), x[:, -1])
        values = (H @ psi)[labels] / psi[labels]
        opts = dict(operator_streaming=mode[1], operator_streaming_chunk_size=3)
        assert_owned(v.local_estimators(op, **opts).data, values, atol=8e-6)
        mean = values.mean()
        stats, grad = v.expect_and_grad(op, **opts)
        np.testing.assert_allclose(stats.mean, mean, atol=7e-6)
        dlog = (
            evaluate(kind, shifted(p, d, 2e-4), x)
            - evaluate(kind, shifted(p, d, -2e-4), x)
        ) / 4e-4
        expected = 2 * np.real(np.mean(np.conj(dlog) * (values - mean)))
        np.testing.assert_allclose(
            directional_derivative(grad, d, projected), expected, atol=3e-5, rtol=4e-4
        )
