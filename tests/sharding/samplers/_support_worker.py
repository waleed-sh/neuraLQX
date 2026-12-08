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


"""Require every real rank to observe an unreachable chain on the last partition."""

from tests.sharding.cluster import run_worker


def check():
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import multihost_utils

    import jax
    from neuralqx.jax.sharding import place_sample_batch
    from neuralqx.sampler import FunctionalRule
    from neuralqx.sampler import MetropolisSampler
    from neuralqx.utils.errors import NeuralqxRuntimeError
    from tests.samplers.reference import levels
    from tests.sharding.layouts import execution

    def model(params, x):
        return jnp.where(x[:, 0] == 1, 0.0, -jnp.inf)

    def stay(sampler, apply, params, state, key, x):
        return x, None

    tensor = jax.local_device_count()
    with execution(tensor=tensor):
        sampler = MetropolisSampler(
            levels(2),
            n_chains_per_device=3,
            sweep_size=1,
            reset_chains=True,
            rule=FunctionalRule(stay),
        )
        state = sampler.init_state(model, None, key=8)
        x = np.ones((sampler.n_chains, 1), np.int32)
        x[-1] = 0
        sigma = place_sample_batch(jnp.asarray(x))
        state = state.replace(
            sigma=sigma, log_prob=sampler.log_probability(model, None, sigma)
        )
        failed = False
        try:
            jax.block_until_ready(
                sampler.sample(model, None, state=state, chain_length=1)
            )
        except (jax.errors.JaxRuntimeError, NeuralqxRuntimeError) as err:
            failed = "finite wavefunction density" in str(err)
        flags = np.asarray(multihost_utils.process_allgather(np.int32(failed)))
        np.testing.assert_array_equal(flags, np.ones(jax.process_count()))
        good = jnp.ones_like(sigma)
        state = state.replace(
            sigma=good, log_prob=sampler.log_probability(model, None, good)
        )
        samples, _ = sampler.sample(model, None, state=state, chain_length=1)
        for shard in samples.addressable_shards:
            np.testing.assert_array_equal(shard.data, 1)
        jax.effects_barrier()

        # A different proposal connects the same off-support chain to the
        # physical sector. Repair it before storing any point on either rank.
        def flip(sampler, apply, params, state, key, x):
            return 1 - x, None

        connected = sampler.replace(rule=FunctionalRule(flip))
        initial = state.replace(
            sigma=sigma, log_prob=connected.log_probability(model, None, sigma)
        )
        samples, end = connected.sample(model, None, state=initial, chain_length=2)
        for shard in samples.addressable_shards:
            np.testing.assert_array_equal(shard.data, 1)
        assert int(end.n_steps) == 2 * connected.n_chains and int(end.n_accepted) == 0


if __name__ == "__main__":
    run_worker(check)
