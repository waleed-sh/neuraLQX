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


"""Finite-state Metropolis references on independent device partitions."""

from hashlib import sha256

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from tests.samplers.reference import assert_frequencies
from tests.samplers.reference import log_model
from tests.samplers.reference import metropolis_matrix
from tests.samplers.reference import table_indices


def independent_step(sampler, basis, components, seed, replicates):
    p = jnp.linspace(-0.15, 0.26, basis.shape[1])
    mass = np.exp(sampler.machine_pow * (basis @ np.asarray(p)))
    expected = sum(
        weight * metropolis_matrix(proposal, mass) for weight, proposal in components
    )
    np.testing.assert_allclose(
        mass[:, None] * expected, (mass[:, None] * expected).T, atol=1e-12
    )
    # Each worker gets every source row. A dead worker or a lost chain cannot hide in a pooled mean.
    local_ids = np.tile(np.arange(len(basis)), replicates)
    sources = np.tile(basis[local_ids], (sampler.sample_device_count, 1))
    sigma = place_sample_batch(jnp.asarray(sources, dtype=sampler.dtype))
    state = sampler.init_state(log_model, p, key=seed).replace(sigma=sigma)
    state = state.replace(log_prob=sampler.log_probability(log_model, p, sigma))
    (rows, logs), end = sampler.sample(
        log_model, p, state=state, chain_length=1, return_log_probabilities=True
    )
    assert len(rows.addressable_shards) == jax.local_device_count()
    digests = []
    for shard, log_shard in zip(
        rows.addressable_shards, logs.addressable_shards, strict=True
    ):
        assert shard.device == log_shard.device
        y = np.asarray(shard.data)[:, 0]
        dest = table_indices(y, basis)
        counts = np.bincount(
            local_ids * len(basis) + dest, minlength=len(basis) ** 2
        ).reshape(expected.shape)
        assert_frequencies(counts, replicates, expected)
        np.testing.assert_allclose(
            np.asarray(log_shard.data)[:, 0],
            y @ np.asarray(p) * sampler.machine_pow,
            atol=1e-6,
        )
        digests.append(np.frombuffer(sha256(y.tobytes()).digest(), np.uint8))
    if np.any((expected > 0) & (expected < 1)):
        streams = np.stack(digests)
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils

            streams = np.asarray(multihost_utils.process_allgather(streams, tiled=True))
        assert len(np.unique(streams, axis=0)) == sampler.sample_device_count
    assert int(end.n_steps) == sampler.n_chains
