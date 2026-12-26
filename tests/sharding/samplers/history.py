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


"""Exercise chain-local rule memory alongside shared lookup data of the same length."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisSampler
from tests.samplers.reference import levels
from tests.sharding.layouts import check_slices


def finite_log(parameters, x):
    return jnp.zeros(x.shape[0])


finite_log.has_projector = False


def history_sampler(reset_chains):
    def initialize(sampler, apply, parameters, key):
        ids = jnp.arange(sampler.n_chains, dtype=jnp.int32)
        return {
            "tags": place_sample_batch(ids + 2 * jax.random.randint(key, (), 0, 5)),
            "visits": place_sample_batch(jnp.zeros((sampler.n_chains, 2), jnp.int32)),
            "shared": ids[::-1],
            "steps": jnp.int32(0),
        }

    def start(sampler, apply, parameters, state, key):
        history = state.rule_state
        return ((history["tags"] + history["shared"][0]) % 2)[:, None]

    def flip(sampler, apply, parameters, state, key, sigma):
        history = state.rule_state
        assert history["shared"].shape == (sampler.n_chains,)
        return (
            1 - sigma,
            None,
            {
                **history,
                "visits": history["visits"] + (sigma == jnp.arange(2)),
                "steps": history["steps"] + 1,
            },
        )

    def clear(sampler, apply, parameters, state):
        return {
            **state.rule_state,
            "visits": jnp.zeros_like(state.rule_state["visits"]),
            "steps": jnp.int32(0),
        }

    rule = FunctionalRule(
        flip, init_state_fn=initialize, random_state_fn=start, reset_fn=clear
    )
    return MetropolisSampler(
        levels(2),
        rule=rule,
        n_chains_per_device=5,
        sweep_size=1,
        reset_chains=reset_chains,
    )


def check_history(reset_chains, compiled_start=False):
    sampler = history_sampler(reset_chains)
    n = sampler.n_chains
    partitions = sampler.sample_device_count
    if compiled_start:
        initial = jax.jit(lambda key: sampler.reset(finite_log, None, key=key))(
            jax.random.key(19)
        )
    else:
        initial = sampler.reset(finite_log, None, key=19)
    start_labels = (np.arange(n) + n - 1) % 2
    check_slices(initial.sigma, start_labels[:, None], partitions=partitions)
    advance = jax.jit(
        lambda state: sampler.sample(finite_log, None, state=state, chain_length=3)
    )
    _, end = advance(initial)
    check_slices(
        end.rule_state["visits"],
        np.stack((2 - start_labels, 1 + start_labels), axis=1),
        partitions=partitions,
    )
    check_slices(end.rule_state["shared"], np.arange(n)[::-1], partitions=1)
    assert end.rule_state["steps"].sharding.is_fully_replicated
    assert int(end.rule_state["steps"]) == 3
    _, continued = advance(end)
    check_slices(
        continued.rule_state["visits"], np.full((n, 2), 3), partitions=partitions
    )
    assert int(continued.rule_state["steps"]) == 6
    restarted = jax.jit(lambda state: sampler.reset(finite_log, None, state=state))(
        continued
    )
    check_slices(
        restarted.rule_state["visits"], np.zeros((n, 2)), partitions=partitions
    )
    assert int(restarted.rule_state["steps"]) == 0
