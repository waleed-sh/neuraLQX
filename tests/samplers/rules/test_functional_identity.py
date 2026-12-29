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


"""Static and pytree caches must agree on every functional sampler callback."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisSampler
from neuralqx.utils.struct import field
from tests.samplers.reference import levels


class _Offset:
    """An unhashable callable whose equality cannot be used as a cache key."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        raise AssertionError("Rule comparison invoked the user callback's equality")

    def __call__(self, sampler, apply_fn, parameters, *args):
        return parameters + self.value


_HOOKS = ("transition_fn", "random_state_fn", "init_state_fn", "reset_fn")


def test_rule_identity_uses_callback_references_and_name_without_reading_buffers():
    value = jnp.array(1)
    hook = _Offset(value)
    rule = FunctionalRule(hook, name="move")
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        same = FunctionalRule(hook, name="move")
        assert same == rule and hash(same) == hash(rule)
        assert rule != rule.replace(name="other")
        assert rule != object()
        assert jax.tree.leaves(rule) == []
        assert jax.tree.structure(same) == jax.tree.structure(rule)
        for name in _HOOKS:
            # Even callbacks closing over the same array have separate identities.
            changed = rule.replace(**{name: _Offset(value)})
            assert changed != rule
            assert len({rule, same, changed}) == 2
            assert jax.tree.structure(changed) != jax.tree.structure(rule)


def test_extended_rules_keep_their_additional_configuration():
    class Extended(FunctionalRule):
        scale: int = field(static=True, default=1)

    class Buffered(FunctionalRule):
        values: jax.Array = field(default=None)

    hook = _Offset(1)
    rule = Extended(hook)
    assert rule == Extended(hook)
    assert rule != rule.replace(scale=2)
    buffered = Buffered(hook, values=jnp.ones(2))
    changed = buffered.replace(values=jnp.zeros(2))
    with jax.transfer_guard("disallow"):
        assert buffered != changed


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
def test_static_rule_switches_each_callback_and_reuses_equivalent_wrappers():
    @jax.jit(static_argnums=0)
    def evaluate(rule, x):
        return jnp.stack(
            (
                rule.transition(None, None, x, None, None, x),
                rule.random_state_local(None, None, x, None, None),
                rule.init_state(None, None, x, None),
                rule.reset(None, None, x, None),
            )
        )

    hook = _Offset(1)
    rule = FunctionalRule(**dict.fromkeys(_HOOKS, hook))
    x = jnp.int32(5)
    np.testing.assert_array_equal(evaluate(rule, x), [6] * 4)
    for index, name in enumerate(_HOOKS):
        changed = rule.replace(**{name: _Offset(2)})
        expected = [6] * 4
        expected[index] = 7
        np.testing.assert_array_equal(evaluate(changed, x), expected)
    with jax.no_tracing():
        repeated = evaluate(FunctionalRule(**dict.fromkeys(_HOOKS, hook)), x)
    np.testing.assert_array_equal(repeated, [6] * 4)


@pytest.mark.jaxjit
def test_static_rule_switches_between_default_and_custom_initial_draws():
    rule = FunctionalRule(lambda s, a, p, st, k, x: (x, None))
    sampler = MetropolisSampler(levels(2), rule=rule, n_chains=8)

    def complement(sampler, apply, params, state, key):
        return 1 - sampler.hilbert.random_state(key, sampler.n_batches, dtype=sampler.dtype)

    @jax.jit(static_argnums=0)
    def draw(active, key):
        return active.random_state_local(sampler, None, None, None, key)

    key = jax.random.key(42)
    expected = sampler.hilbert.random_state(key, sampler.n_batches, dtype=sampler.dtype)
    custom = rule.replace(random_state_fn=complement)
    np.testing.assert_array_equal(draw(rule, key), expected)
    np.testing.assert_array_equal(draw(custom, key), 1 - expected)
    np.testing.assert_array_equal(draw(custom.replace(random_state_fn=None), key), expected)


@pytest.mark.jaxjit
def test_static_reset_switches_the_compiled_metropolis_chain_without_host_effects():
    def uniform(params, x):
        return jnp.zeros(x.shape[:-1])

    uniform.has_projector = False

    def propose(sampler, apply, params, state, key, sigma):
        return jnp.full_like(sigma, state.rule_state), None

    rule = FunctionalRule(
        propose, init_state_fn=lambda *args: jnp.int32(0), reset_fn=lambda *args: jnp.int32(1)
    )
    other = rule.replace(reset_fn=lambda *args: jnp.int32(2))
    sampler = MetropolisSampler(levels(3), rule=rule, n_chains=8, sweep_size=1)
    start = sampler.init_state(uniform, None, key=7)

    def resume(active_rule, state):
        active = sampler.replace(rule=active_rule)
        state = active.reset(uniform, None, state=state)
        return active.sample(uniform, None, state=state, chain_length=2)[0]

    assert not jax.make_jaxpr(resume, static_argnums=0)(rule, start).effects
    compiled = jax.jit(resume, static_argnums=0)
    for current, expected in ((rule, 1), (other, 2), (rule, 1)):
        with jax.transfer_guard_device_to_host("disallow_explicit"):
            samples = jax.block_until_ready(compiled(current, start))
        np.testing.assert_array_equal(samples, expected)
