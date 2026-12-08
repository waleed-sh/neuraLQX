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


"""Round-trip the actual per-partition RNG streams through a sampler checkpoint."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.samplers.reference import levels
from tests.samplers.reference import log_model


def sampling_state(chains, seed):
    return VariationalState(
        sampler=MetropolisLocal(levels(3, 2), n_chains_per_device=chains),
        apply_fn=log_model,
        parameters=jnp.array([0.13, -0.27]),
        n_samples=chains * jax.device_count() * 3,
        seed=seed,
    )


def equal_local_slices(first, second):
    assert first.shape == second.shape and first.dtype == second.dtype
    assert first.sharding.is_equivalent_to(second.sharding, first.ndim)
    for a, b in zip(first.addressable_shards, second.addressable_shards, strict=True):
        assert a.device == b.device and a.index == b.index
        np.testing.assert_array_equal(a.data, b.data)


def round_trip(path, include_samples):
    source = sampling_state(5, 64 + 13 * jax.process_index())
    before, _ = source.sample()
    source.save(path, include_samples=include_samples)
    keys = jax.random.key_data(source.sampler_state.rng)
    counters = source.sampler_state.n_accepted_per_chain
    expected, _ = source.sample()
    restored = sampling_state(5, 171)
    restored.load(path)
    equal_local_slices(keys, jax.random.key_data(restored.sampler_state.rng))
    equal_local_slices(counters, restored.sampler_state.n_accepted_per_chain)
    if include_samples:
        equal_local_slices(before, restored.samples)
    equal_local_slices(expected, restored.sample()[0])
    equal_local_slices(
        jax.random.key_data(source.sampler_state.rng),
        jax.random.key_data(restored.sampler_state.rng),
    )
