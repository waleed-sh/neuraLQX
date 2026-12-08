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


"""Born equilibrium reached independently from the same initial state on each device."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import chisquare

from neuralqx.jax.sharding import place_sample_batch
from tests.samplers.metropolis.test_equilibrium import ensemble
from tests.samplers.reference import log_model
from tests.samplers.reference import table_indices
from tests.sharding.layouts import execution

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize(
    "family", ["local", "neighbor", "exchange", "u1", "su2", "su2-exchange"]
)
@pytest.mark.parametrize("seed", [31, 83])
def test_burn_in_and_long_run_observables_follow_the_enumerated_sector(family, seed):
    with execution():
        sampler, basis = ensemble(family)
        sampler = sampler.replace(n_chains_per_device=128)
        p = jnp.linspace(-0.2, 0.17, basis.shape[1]) + 1j * jnp.linspace(
            0.1, -0.4, basis.shape[1]
        )
        logp = 2 * np.real(basis @ np.asarray(p))
        pi = np.exp(logp - logp.max())
        pi /= pi.sum()
        initial = sampler.reset(log_model, p, key=seed)
        x = place_sample_batch(
            jnp.asarray(np.broadcast_to(basis[0], initial.sigma.shape), sampler.dtype)
        )
        initial = initial.replace(
            sigma=x, log_prob=sampler.log_probability(log_model, p, x)
        )
        _, state = sampler.sample(log_model, p, state=initial, chain_length=128)
        rows, _ = sampler.sample(log_model, p, state=state, chain_length=64)
        for shard in rows.addressable_shards:
            block = np.asarray(shard.data)
            indices = table_indices(block.reshape(-1, basis.shape[1]), basis).reshape(
                block.shape[:2]
            )
            chain_means = np.eye(len(basis))[indices].mean(1)
            err = chain_means.std(0, ddof=1) / np.sqrt(len(block))
            np.testing.assert_array_less(
                np.abs(chain_means.mean(0) - pi), 7 * err + 1e-6
            )
            counts = np.bincount(indices[:, -1], minlength=len(basis))
            assert chisquare(counts, len(block) * pi).pvalue > 1e-7
