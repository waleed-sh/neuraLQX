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


"""PRNG replay, resuming chains, finite support, and public sample layout."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import LinearConstraint
from neuralqx.sampler import AbstractSamplerState
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import TransitionOutput
from neuralqx.sampler.rules.base import normalize_transition_output
from neuralqx.utils.errors import NeuralqxRuntimeError

from ..reference import levels
from ..reference import log_model


@pytest.mark.jaxjit
@pytest.mark.parametrize("redraw", [False, True])
def test_constrained_initialization_and_explicit_redraw(redraw):
    p = jnp.zeros(3)
    key = jax.random.key(42)

    def initialize(sampler, k):
        state = sampler.init_state(log_model, p, k)
        if redraw:
            return sampler.reset(log_model, p, state=state)
        return state

    def make_sampler(total):
        constraint = CallableDiscreteConstraint(lambda x: x.sum(-1) == total)
        space = levels(2, 3).with_constraint(constraint)
        return MetropolisLocal(space, n_chains=8, reset_chains=redraw)

    compiled = jax.jit(initialize)
    for total in (1, 2):
        sampler = make_sampler(total)
        expected = initialize(sampler, key)
        actual = compiled(sampler, key)
        np.testing.assert_array_equal(actual.sigma, expected.sigma)
        np.testing.assert_array_equal(actual.sigma.sum(-1), total)

    impossible = make_sampler(9)
    with pytest.raises(NeuralqxRuntimeError, match="rejection"):
        initialize(impossible, key)
    with pytest.raises(jax.errors.JaxRuntimeError, match="rejection"):
        jax.block_until_ready(compiled(impossible, key))


@pytest.mark.jaxjit
def test_rejection_checks_stay_out_of_ordinary_reset_and_compiled_chain():
    def model(params, x):
        return log_model(params, x)

    model.has_projector = False
    space = levels(2, 3).with_constraint(LinearConstraint.sum((0, 1, 2), 1))
    sampler = MetropolisLocal(space, n_chains=8, sweep_size=2)
    p = jnp.zeros(3)
    initial = sampler.init_state(model, p, key=7)

    def resume(state):
        state = sampler.reset(model, p, state=state)
        return sampler.sample(model, p, state=state, chain_length=3)

    assert not jax.make_jaxpr(resume)(initial).effects
    executable = jax.jit(resume).lower(initial).compile()
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        batch, _ = jax.block_until_ready(executable(initial))
    np.testing.assert_array_equal(batch.sum(-1), 1)


@pytest.mark.jaxjit
def test_rule_array_inputs_are_dynamic_and_opaque_transitions_remain_distinct():
    from neuralqx.sampler.rules.base import AbstractTransitionRule
    from neuralqx.utils.struct import field

    class Proposal(AbstractTransitionRule):
        target: jax.Array
        site: int = field(static=True)

        def transition(self, sampler, apply_fn, parameters, sampler_state, key, sigma):
            return sigma.at[:, self.site].set(self.target), None

    h = levels(3, 2)

    def uniform(params, x):
        return jnp.zeros(x.shape[:-1])

    def sampler(rule):
        return MetropolisSampler(h, rule=rule, n_chains=5, sweep_size=1)

    # Keep the initial state fixed so any incorrect capture of a previous
    # target, site or transition function is immediately observable.
    start = sampler(Proposal(jnp.int32(1), 0)).reset(uniform, None, key=7)
    start = start.replace(sigma=jnp.zeros_like(start.sigma))

    def draw(rule):
        return sampler(rule).sample(uniform, None, state=start, chain_length=1)[0][
            :, 0, :
        ]

    first = Proposal(jnp.int32(1), 0)
    other = Proposal(jnp.int32(2), 0)
    assert jax.tree.structure(sampler(first)) == jax.tree.structure(sampler(other))
    np.testing.assert_array_equal(draw(first), np.tile([1, 0], (5, 1)))
    np.testing.assert_array_equal(draw(other), np.tile([2, 0], (5, 1)))
    np.testing.assert_array_equal(draw(other.replace(site=1)), np.tile([0, 2], (5, 1)))

    def fill(value):
        return FunctionalRule(lambda s, a, p, st, k, x: (jnp.full_like(x, value), None))

    np.testing.assert_array_equal(draw(fill(1)), 1)
    np.testing.assert_array_equal(draw(fill(2)), 2)


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
@pytest.mark.parametrize("sweep", [1, 3])
@pytest.mark.parametrize("chunk", [None, 3])
def test_checkpoint_continuation_matches_one_pass_and_iterator(factory, sweep, chunk):
    sampler = factory(levels(4, 2), n_chains=5, sweep_size=sweep, chunk_size=chunk)
    pars = jnp.array([0.2 + 0.9j, -0.3 - 0.8j])
    state = sampler.reset(log_model, pars, key=13)
    (whole, logs), end = sampler.sample(
        log_model, pars, state=state, chain_length=7, return_log_probabilities=True
    )
    first, mid = sampler.sample(log_model, pars, state=state, chain_length=2)
    second, last = sampler.sample(log_model, pars, state=mid, chain_length=5)
    np.testing.assert_array_equal(whole, jnp.concatenate([first, second], axis=1))
    np.testing.assert_array_equal(
        whole,
        np.stack(
            list(sampler.samples(log_model, pars, key=13, chain_length=7)), axis=1
        ),
    )
    np.testing.assert_array_equal(end.sigma, whole[:, -1])
    np.testing.assert_array_equal(end.n_accepted_per_chain, last.n_accepted_per_chain)
    np.testing.assert_array_equal(
        jax.random.key_data(end.rng), jax.random.key_data(last.rng)
    )
    np.testing.assert_allclose(
        logs, 2 * np.real(np.asarray(whole) @ np.asarray(pars)), atol=3e-7
    )
    assert (
        whole.shape == (5, 7, 2)
        and end.n_steps == 5 * 7 * sweep
        and mid.n_steps == 5 * 2 * sweep
    )
    assert float(end.acceptance) == pytest.approx(
        int(end.n_accepted) / int(end.n_steps), abs=2e-7
    )
    assert (
        not sampler.is_exact
        and sampler.sample_device_count == 1
        and sampler.n_batches == 5
    )


@pytest.mark.parametrize("reset_chains", [False, True])
def test_reset_refreshes_model_density_and_rule_metadata(reset_chains):
    def identity(sampler, apply, params, state, key, sigma):
        return sigma, None, state.rule_state + 1

    def initialize(sampler, apply, params, state, key):
        return jnp.broadcast_to(
            jnp.asarray(params, dtype=jnp.int32), (sampler.n_batches, 1)
        )

    rule = FunctionalRule(
        identity,
        random_state_fn=initialize,
        init_state_fn=lambda *args: jnp.int32(1),
        reset_fn=lambda s, a, p, st: st.rule_state + 10,
    )
    sampler = MetropolisSampler(
        levels(3), rule=rule, n_chains=3, sweep_size=2, reset_chains=reset_chains
    )

    def model(p, x):
        return p * x[:, 0]

    state = sampler.reset(model, 1.0, key=12)
    _, old = sampler.sample(model, 1.0, state=state, chain_length=2)
    new = sampler.reset(model, 2.0, old)
    np.testing.assert_array_equal(new.sigma, 2 if reset_chains else 1)
    np.testing.assert_array_equal(new.log_prob, 4 * np.asarray(new.sigma[:, 0]))
    assert int(old.n_steps) == 12 and int(new.n_steps) == 0 and int(new.n_accepted) == 0
    assert int(old.rule_state) == 15 and int(new.rule_state) == 25
    assert np.isnan(new.acceptance)


@pytest.mark.parametrize("key", [23, jax.random.key(23), jax.random.PRNGKey(23)])
def test_seed_forms_reproduce_identical_chains(key):
    sampler = MetropolisLocal(levels(3, 2), n_chains=3)
    pars = jnp.zeros(2)
    expected, _ = sampler.sample(log_model, pars, key=23, chain_length=3)
    samples, _ = sampler.sample(log_model, pars, key=key, chain_length=3)
    np.testing.assert_array_equal(samples, expected)


@pytest.mark.parametrize(
    "requested,length",
    [(1, 1), (3, 1), (4, 1), (5, 1), (6, 2), (7, 2), (8, 2), (9, 2), (10, 3)],
)
def test_sample_count_is_nearest_complete_chain_batch(requested, length):
    sampler = MetropolisLocal(levels(2), n_chains_per_device=4)
    if requested == 4 * length:
        samples, _ = sampler.sample(log_model, jnp.zeros(1), n_samples=requested, key=1)
    else:
        with pytest.warns(UserWarning, match="not divisible"):
            samples, _ = sampler.sample(
                log_model, jnp.zeros(1), n_samples=requested, key=1
            )
    assert samples.shape == (4, length, 1)


def test_projected_state_enters_finite_support_before_counting_samples():
    sampler = MetropolisLocal(levels(2), n_chains=4, sweep_size=2)

    def projected(p, sigma):
        return jnp.where(sigma[:, 0] == 1, 0.0, -jnp.inf)

    state = sampler.reset(projected, None, key=8)
    state = state.replace(
        sigma=jnp.zeros_like(state.sigma), log_prob=jnp.full(4, -jnp.inf)
    )
    (samples, logs), state = sampler.sample(
        projected, None, state=state, chain_length=4, return_log_probabilities=True
    )
    np.testing.assert_array_equal(samples, 1)
    np.testing.assert_array_equal(logs, 0.0)
    assert state.n_steps == 32 and state.n_accepted == 0


def test_unreachable_projected_support_reports_failure():
    sampler = MetropolisLocal(levels(2), n_chains=1, sweep_size=1)

    def projected(p, x):
        return jnp.full((len(x),), -jnp.inf)

    with pytest.raises(Exception, match="could not initialize every chain"):
        samples, _ = sampler.sample(projected, None, chain_length=1, key=12)
        samples.block_until_ready()


@pytest.mark.parametrize(
    "previous,result,expected",
    [
        (3, lambda x: x, 3),
        (3, lambda x: (x, None), 3),
        (3, lambda x: (x, None, None), 3),
        (3, lambda x: (x, None, 5), 5),
        (3, lambda x: TransitionOutput(x, None, None), 3),
        (3, lambda x: TransitionOutput(x, None, 7), 7),
    ],
)
def test_proposal_output_normalization(previous, result, expected):
    x = jnp.array([[2]])
    output = normalize_transition_output(result(x), previous)
    assert output.rule_state == expected and output.log_correction is None
    np.testing.assert_array_equal(output.sigma, x)


@pytest.mark.parametrize(
    "options,exception",
    [
        ({"rule": 2}, TypeError),
        ({"reset_chains": 1}, TypeError),
        ({"sweep_size": 0}, ValueError),
        ({"n_chains": 0}, ValueError),
        ({"n_chains_per_device": 0}, ValueError),
        ({"n_chains": 1, "n_chains_per_device": 1}, ValueError),
        ({"importance_sampling": "enabled"}, TypeError),
        ({"machine_pow": 2j}, ValueError),
        ({"chunk_size": 0}, ValueError),
        ({"importance_sampling": True, "machine_pow": 1}, ValueError),
        ({"operator_blur": object(), "machine_pow": 1}, ValueError),
    ],
)
def test_invalid_sampler_inputs(options, exception):
    with pytest.raises(exception):
        MetropolisSampler(levels(), **options)


@pytest.mark.parametrize(
    "kwargs",
    [{"n_samples": 0}, {"chain_length": -1}, {"n_samples": 2, "chain_length": 2}],
)
def test_invalid_scheduling_arguments(kwargs):
    with pytest.raises(ValueError):
        MetropolisLocal(levels()).sample(log_model, jnp.zeros(1), key=1, **kwargs)


def test_malformed_rule_or_model_output_fails_at_the_sampler_boundary():
    for bad in [(), (1,), (1, 2, 3, 4)]:
        with pytest.raises(TypeError, match="Transition rules"):
            normalize_transition_output(bad, None)
    with pytest.raises(TypeError, match="DiscreteHilbertSpace"):
        MetropolisLocal(object())
    sampler = MetropolisLocal(levels(), n_chains=2)
    with pytest.raises(ValueError, match="scalar per chain"):
        sampler.reset(lambda p, x: jnp.ones((len(x), 2)), None, key=3)
    with pytest.raises(TypeError, match="MetropolisSamplerState"):
        sampler.sample(
            log_model, jnp.ones(1), state=AbstractSamplerState(), chain_length=1
        )
    rule = FunctionalRule(lambda *args: jnp.zeros((1, 1), jnp.int32))
    with pytest.raises(ValueError, match="sample shape"):
        MetropolisSampler(levels(), rule=rule, n_chains=2).sample(
            log_model, jnp.ones(1), key=9, chain_length=1
        )


@pytest.mark.parametrize("initial", [{"n_chains": 5}, {"n_chains_per_device": 5}])
@pytest.mark.parametrize(
    "updates,expected",
    [
        ({}, 5),
        ({"chunk_size": 3}, 5),
        ({"n_chains": 2}, 2),
        ({"n_chains_per_device": 3}, 3),
        ({"n_chains": None, "n_chains_per_device": 4}, 4),
    ],
)
def test_replacing_sampler_preserves_or_recomputes_counts(initial, updates, expected):
    sampler = MetropolisLocal(levels(), **initial)
    copied = sampler.replace(**updates)
    assert sampler.n_chains == 5
    assert copied.n_batches == copied.n_chains == copied.n_chains_per_device == expected
    draws, _ = copied.sample(log_model, jnp.array([0.25]), key=4, chain_length=2)
    assert draws.shape == (expected, 2, 1)
    with pytest.raises(ValueError, match="not both"):
        sampler.replace(n_chains=2, n_chains_per_device=2)
