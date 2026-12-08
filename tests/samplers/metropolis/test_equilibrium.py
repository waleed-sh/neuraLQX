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


"""Equilibrium of each public proposal family after burn-in from a single configuration."""

from itertools import permutations

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chisquare

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import MetropolisSU2
from neuralqx.sampler import MetropolisU1Gauge
from neuralqx.sampler import SU2ExchangeRule

from ..reference import levels
from ..reference import log_model
from ..reference import table_indices
from ..rules.su2_reference import dipole_states


def ensemble(family):
    n = 192
    if family in ("local", "neighbor"):
        factory = MetropolisLocal if family == "local" else MetropolisNeighbor
        return factory(levels(4), n_chains=n, sweep_size=1), np.arange(4)[:, None]
    if family == "exchange":
        basis = np.asarray(sorted(set(permutations((0, 0, 1, 1)))))
        return (
            MetropolisExchange(
                levels(2, 4),
                clusters=[(0, 1), (1, 2), (2, 3), (3, 0)],
                probabilities=[1, 3, 2, 1],
                n_chains=n,
                sweep_size=1,
            ),
            basis,
        )
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    if family == "u1":
        h = U1GaugeInvariantHilbert(
            Graph([(a, b), (b, c), (c, a)]), cutoff=1, auto_constraint=True
        )
        return MetropolisU1Gauge(
            h, adjacency=True, n_chains=n, sweep_size=1
        ), np.repeat(np.arange(-1, 2)[:, None], 3, axis=1)
    h = SU2Hilbert(Graph([(a, b, k) for k in range(4)]), two_j_max=1)
    if family == "su2-exchange":
        basis = dipole_states(4, 1, (1, 1, 1, 1))
        return (
            MetropolisSampler(h, rule=SU2ExchangeRule(), n_chains=n, sweep_size=2),
            basis,
        )
    return MetropolisSU2(h, n_chains=n, sweep_size=2), dipole_states(4, 1, None)


@pytest.mark.parametrize(
    "family", ["local", "neighbor", "exchange", "u1", "su2", "su2-exchange"]
)
@pytest.mark.parametrize("seed", [17, 89])
def test_public_chains_reach_enumerated_equilibrium(family, seed):
    sampler, basis = ensemble(family)
    d = basis.shape[1]
    params = jnp.linspace(-0.19, 0.25, d) + 1j * jnp.linspace(0.4, -0.7, d)
    logmass = 2 * np.real(basis @ np.asarray(params))
    pi = np.exp(logmass - logmass.max())
    pi /= pi.sum()
    initial = sampler.reset(log_model, params, key=seed)
    x = jnp.broadcast_to(jnp.asarray(basis[0], sampler.dtype), initial.sigma.shape)
    initial = initial.replace(
        sigma=x, log_prob=sampler.log_probability(log_model, params, x)
    )
    _, warm = sampler.sample(log_model, params, state=initial, chain_length=128)
    (samples, logs), _ = sampler.sample(
        log_model, params, state=warm, chain_length=96, return_log_probabilities=True
    )
    labels = table_indices(samples.reshape(-1, d), basis).reshape(samples.shape[:2])
    np.testing.assert_allclose(logs, logmass[labels], atol=2e-6)
    fractions = np.eye(len(basis))[labels].mean(axis=1)
    uncertainty = fractions.std(axis=0, ddof=1) / np.sqrt(sampler.n_chains)
    assert np.all(np.abs(fractions.mean(axis=0) - pi) < 7 * uncertainty + 1e-6)
    # Endpoints from separate chains have no within-chain autocorrelation.
    counts = np.bincount(labels[:, -1], minlength=len(basis))
    assert chisquare(counts, sampler.n_chains * pi).pvalue > 1e-7


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
def test_adding_a_constant_or_a_configuration_dependent_phase_preserves_chain(factory):
    sampler = factory(levels(4, 2), n_chains=19, sweep_size=3)
    p = jnp.array([0.3, -0.25])

    def shifted(p, x):
        return log_model(p, x) + 11.0 + 1j * jnp.sin(x[:, 0] + x[:, 1])

    a, _ = sampler.sample(log_model, p, key=58, chain_length=36)
    (b, logb), _ = sampler.sample(
        shifted, p, key=58, chain_length=36, return_log_probabilities=True
    )
    np.testing.assert_array_equal(a, b)
    np.testing.assert_allclose(
        logb, 22.0 + 2 * (np.asarray(a) @ np.asarray(p)), atol=2e-6
    )


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
def test_eager_jit_and_ragged_model_chunks_agree(factory):
    params = jnp.array([0.19, -0.37])
    sampler = factory(levels(3, 2), n_chains=7, sweep_size=2)
    x, state = sampler.sample(log_model, params, key=23, chain_length=4)
    for chunk in (1, 3, 16):
        y, other = sampler.replace(chunk_size=chunk).sample(
            log_model, params, key=23, chain_length=4
        )
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(
            state.n_accepted_per_chain, other.n_accepted_per_chain
        )
    with jax.disable_jit():
        y, _ = sampler.sample(log_model, params, key=23, chain_length=4)
    np.testing.assert_array_equal(x, y)
