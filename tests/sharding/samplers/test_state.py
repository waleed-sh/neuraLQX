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


"""Chain ownership, PRNG streams, reset, resume, and public single-step sampling."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor
from neuralqx.vqs import VariationalState
from tests.nn.reference import make_model
from tests.samplers.reference import levels
from tests.samplers.reference import log_model
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("exchange", [False, True])
@pytest.mark.parametrize("samples,tensor", [(True, 1), (True, 2), (False, 2)])
def test_fused_discard_preserves_chain_and_stream(exchange, samples, tensor):
    if tensor > 1:
        needs_tensor_group()
    with execution(samples=samples, tensor=tensor if samples else jax.device_count()):
        h = levels(2, 4)
        opts = dict(n_chains=2 * jax.device_count(), sweep_size=3)
        sampler = (
            MetropolisExchange(h, clusters=[(0, 1), (1, 2), (2, 3)], **opts)
            if exchange
            else MetropolisLocal(h, **opts)
        )
        state = VariationalState(
            sampler,
            make_model("mlp", width=2 * jax.device_count()),
            n_samples=5 * sampler.n_chains,
            n_discard_per_chain=7,
            seed=42,
        )
        start = state.sampler_state
        apply, variables = state._sampling_inputs()
        _, warm = sampler.sample(apply, variables, state=start, chain_length=7)
        (expected, logs), end = sampler.sample(
            apply, variables, state=warm, chain_length=5, return_log_probabilities=True
        )
        actual, final = state.sample()
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(final.log_prob, logs[:, -1])
        np.testing.assert_array_equal(
            jax.random.key_data(final.rng), jax.random.key_data(end.rng)
        )
        for field in ("sigma", "log_prob", "n_steps", "n_accepted_per_chain"):
            np.testing.assert_array_equal(getattr(final, field), getattr(end, field))


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
def test_fresh_sharded_sampler_reuses_initialization_reset_and_chain(factory):
    with execution():
        hilbert = levels(4, 2)
        p = jnp.array([0.12, -0.08])
        traces = []

        def model(params, x):
            # Count actual traces. A compiled support check contains a host
            # callback, for which JAX may re-enter Python without tracing.
            traces.append(x.shape)
            return log_model(params, x)

        def draw(seed):
            sampler = factory(hilbert, n_chains_per_device=5, sweep_size=3)
            start = sampler.reset(model, p, key=seed)
            batch, end = sampler.sample(model, p, state=start, chain_length=4)
            count = len(traces)
            reset = sampler.reset(model, p, state=end)
            assert len(traces) == count
            return batch, reset.sigma, jax.random.key_data(reset.rng)

        first = draw(12)
        expected_traces = len(traces)
        assert expected_traces > 0
        with jax.transfer_guard_device_to_host("disallow_explicit"):
            replay = draw(12)
            other = draw(29)
        assert len(traces) == expected_traces
        for observed, expected in zip(replay, first, strict=True):
            check_slices(observed, np.asarray(expected), partitions=jax.device_count())
        assert not np.array_equal(first[2], other[2])


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("reset_chains", [True, False])
@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
def test_shards_keep_distinct_streams_and_resuming_replays_the_same_samples(
    factory, reset_chains, tensor
):
    if tensor == 2:
        needs_tensor_group()
    with execution(
        tensor=tensor, mesh_sample_axis_name="walkers", mesh_tensor_axis_name="weights"
    ):
        n = jax.device_count() // tensor
        sampler = factory(
            levels(3, 2), n_chains_per_device=8, sweep_size=2, reset_chains=reset_chains
        )
        p = jnp.array([0.31, -0.22])
        state = sampler.reset(log_model, p, key=197)
        assert sampler.n_chains == 8 * n and sampler.sample_device_count == n
        for array in (state.sigma, state.log_prob, state.n_accepted_per_chain):
            check_slices(array, np.asarray(array), partitions=n)
        keys = jax.random.key_data(state.rng)
        assert len(np.unique(keys, axis=0)) == n
        check_slices(keys, np.asarray(keys), partitions=n)
        (full, logs), end = sampler.sample(
            log_model, p, state=state, chain_length=7, return_log_probabilities=True
        )
        a, middle = sampler.sample(log_model, p, state=state, chain_length=3)
        b, resumed = sampler.sample(log_model, p, state=middle, chain_length=4)
        joined = np.concatenate((a, b), axis=1)
        check_slices(full, joined, partitions=n)
        check_slices(logs, 2 * (joined @ np.asarray(p)), partitions=n, atol=1e-6)
        check_slices(end.sigma, joined[:, -1], partitions=n)
        np.testing.assert_array_equal(
            end.n_accepted_per_chain, resumed.n_accepted_per_chain
        )
        np.testing.assert_array_equal(
            jax.random.key_data(end.rng), jax.random.key_data(resumed.rng)
        )
        assert int(end.n_steps) == sampler.n_chains * 7 * 2
        np.testing.assert_allclose(
            end.acceptance, np.sum(end.n_accepted_per_chain) / int(end.n_steps)
        )
        reset = sampler.reset(log_model, -p, state=end)
        assert int(reset.n_steps) == 0
        check_slices(
            reset.n_accepted_per_chain, np.zeros(sampler.n_chains), partitions=n
        )
        check_slices(
            reset.log_prob,
            -2 * (np.asarray(reset.sigma) @ np.asarray(p)),
            partitions=n,
            atol=1e-6,
        )
        if not reset_chains:
            np.testing.assert_array_equal(reset.sigma, end.sigma)


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
@pytest.mark.installed_wheel
def test_public_sample_next_matches_one_stored_point(factory):
    with execution():
        sampler = factory(levels(4), n_chains_per_device=7, sweep_size=2)
        p = jnp.array([0.17])
        state = sampler.reset(log_model, p, key=51)
        (points, logs), end = sampler.sample(
            log_model, p, state=state, chain_length=1, return_log_probabilities=True
        )
        following, (sigma, log_prob) = sampler.sample_next(log_model, p, state)
        check_slices(sigma, np.asarray(points)[:, 0], partitions=jax.device_count())
        check_slices(log_prob, np.asarray(logs)[:, 0], partitions=jax.device_count())
        np.testing.assert_array_equal(
            following.n_accepted_per_chain, end.n_accepted_per_chain
        )
        np.testing.assert_array_equal(
            jax.random.key_data(following.rng), jax.random.key_data(end.rng)
        )
