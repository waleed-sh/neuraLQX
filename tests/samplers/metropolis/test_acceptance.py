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


"""Metropolis acceptance, wavefunction nodes, and equilibrium under asymmetric proposals."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import MetropolisSamplerState
from neuralqx.sampler import TransitionOutput
from neuralqx.sampler.metropolis.kernel import metropolis_sweep

from ..reference import levels


def tabulated(log_values, sigma):
    return log_values[sigma[:, 0]]


@pytest.mark.parametrize(
    "old_log,new_log,correction,probability",
    [
        (0.0, 0.0, 0.0, 1.0),
        (0.0, -np.log(2), 0.0, 0.25),
        (0.0, np.log(2), 0.0, 1.0),
        (0.0, 0.0, -np.log(2), 0.5),
        (0.0, np.log(2), -np.log(8), 0.5),
        (0.0, -np.inf, 0.0, 0.0),
        (-np.inf, 0.0, 0.0, 1.0),
        (-np.inf, -np.inf, 0.0, 0.0),
        (0.0, np.nan, 0.0, 0.0),
        (0.0, np.inf, 0.0, 0.0),
        (0.0, 1000.0, 0.0, 1.0),
        (0.0, -1000.0, 0.0, 0.0),
        (0.0, 0.0, -np.inf, 0.0),
    ],
)
def test_acceptance_threshold_and_state_counters(
    monkeypatch, old_log, new_log, correction, probability
):
    # Stratifying the acceptance uniforms makes dyadic probabilities exact
    # and exercises the production comparison independently of the RNG stream.
    n = 64

    def uniforms(key, shape):
        assert shape == (n,)
        return (jnp.arange(n) + 0.5) / n

    monkeypatch.setattr(jax.random, "uniform", uniforms)

    def flip(sampler, apply, params, state, key, sigma):
        return TransitionOutput(
            1 - sigma, jnp.full(n, correction), state.rule_state + 1
        )

    sampler = MetropolisSampler(levels(2), rule=FunctionalRule(flip), n_chains=n)
    state = MetropolisSamplerState(
        sigma=jnp.zeros((n, 1), dtype=jnp.int32),
        log_prob=jnp.full(n, 2 * old_log),
        rng=jax.random.key(12),
        rule_state=7,
    )
    new = metropolis_sweep(sampler, tabulated, jnp.array([old_log, new_log]), state)
    decisions = (np.arange(n) + 0.5) / n < probability
    np.testing.assert_array_equal(new.sigma[:, 0], decisions)
    np.testing.assert_array_equal(new.n_accepted_per_chain, decisions)
    np.testing.assert_array_equal(
        new.log_prob,
        np.where(decisions, 2 * new_log, 2 * old_log).astype(new.log_prob.dtype),
    )
    assert int(new.n_steps) == n and int(new.n_accepted) == decisions.sum()
    assert float(new.acceptance) == probability and int(new.rule_state) == 8
    assert not np.array_equal(
        jax.random.key_data(new.rng), jax.random.key_data(state.rng)
    )
    assert int(state.n_steps) == 0 and np.isnan(state.acceptance)


@pytest.mark.parametrize(
    "power,weights",
    [
        (1.0, [1.0, 2.0, 4.0]),
        (2.0, [1.0, 2.0, 4.0]),
        (2.0, [3.0, 1.0, 2.0]),
        (0.5, [4.0, 2.0, 1.0]),
    ],
)
@pytest.mark.parametrize("proposal", [(0.65, 0.25, 0.10), (0.15, 0.30, 0.55)])
def test_independence_sampler_has_exact_born_and_tempered_observables(
    power, weights, proposal
):
    q = jnp.asarray(proposal)

    def draw(sampler, apply, params, state, key, sigma):
        label = jax.random.categorical(key, jnp.log(q), shape=(len(sigma),))
        return label[:, None], jnp.log(q[sigma[:, 0]]) - jnp.log(q[label])

    sampler = MetropolisSampler(
        levels(),
        rule=FunctionalRule(draw),
        machine_pow=power,
        n_chains=256,
        sweep_size=1,
    )
    logs = jnp.log(jnp.asarray(weights)) + 1j * jnp.array([0.6, -0.4, 1.3])
    _, state = sampler.sample(tabulated, logs, key=73, chain_length=64)
    (samples, densities), state = sampler.sample(
        tabulated, logs, state=state, chain_length=192, return_log_probabilities=True
    )
    labels = np.asarray(samples[..., 0])
    probabilities = np.asarray(weights) ** power
    probabilities /= probabilities.sum()
    # Chain averages are independent replicates. Their between-chain error
    # includes autocorrelation of the retained points within each chain.
    observables = np.c_[np.eye(3), [-0.5, 2.0, 5.0]]
    by_chain = observables[labels].mean(axis=1)
    expected = probabilities @ observables
    standard_error = by_chain.std(axis=0, ddof=1) / np.sqrt(len(by_chain))
    assert np.all(np.abs(by_chain.mean(axis=0) - expected) < 7 * standard_error + 1e-6)
    np.testing.assert_allclose(
        densities, power * np.log(np.asarray(weights))[labels], atol=1e-6
    )
    assert 0 < state.acceptance <= 1


@pytest.mark.parametrize("rule_result", ["array", "pair", "triple", "dataclass"])
def test_functional_rng_and_rejection_preserve_the_right_state(rule_result):
    def proposal(sampler, apply, params, state, key, sigma):
        x = (sigma + 1) % 3
        if rule_result == "array":
            return x
        if rule_result == "pair":
            return x, jnp.full(len(x), -jnp.inf)
        if rule_result == "triple":
            return x, None, state.rule_state + 1
        return TransitionOutput(x, jnp.full(len(x), -jnp.inf), state.rule_state + 1)

    sampler = MetropolisSampler(
        levels(),
        rule=FunctionalRule(proposal, init_state_fn=lambda *args: jnp.int32(0)),
        n_chains=3,
        sweep_size=1,
    )
    state = sampler.reset(tabulated, jnp.zeros(3), key=5)
    result, (sigma, logp) = sampler.sample_next(tabulated, jnp.zeros(3), state)
    moves = rule_result in ("array", "triple")
    np.testing.assert_array_equal(sigma, (state.sigma + int(moves)) % 3)
    np.testing.assert_array_equal(logp, 0)
    assert int(result.n_accepted) == 3 * int(moves)
    assert int(result.rule_state) == int(rule_result in ("triple", "dataclass"))
