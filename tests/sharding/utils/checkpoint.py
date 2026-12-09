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


"""Restart a trained-state payload, its importance measure and its per-rank random keys."""

import numpy as np

import jax
from neuralqx import nn
from neuralqx import sampler
from neuralqx import vqs
from tests.samplers.reference import levels
from tests.sharding.nn.expectations import global_values


def check_state_checkpoint(path):
    sites = max(2, jax.device_count())
    hilbert = levels(2, sites)
    rule = sampler.MetropolisLocal(
        hilbert,
        n_chains_per_device=2,
        importance_sampling=sampler.ImportanceSampling(exponent=1.5, adaptive=False),
    )

    def build(seed):
        return vqs.VariationalState(
            rule,
            nn.Jastrow(sites, rngs=91),
            n_samples=4 * jax.device_count(),
            n_discard_per_chain=0,
            seed=seed,
        )

    source = build(12)
    observed = global_values(source.samples)
    probabilities = global_values(source.sample_weights)
    logpsi = global_values(source.log_value(source.samples))
    source.save(path, include_samples=True)
    next_draw = global_values(source.sample()[0])
    resume = build(31)
    resume.load(path)
    np.testing.assert_array_equal(global_values(resume.samples), observed)
    np.testing.assert_array_equal(
        global_values(resume.log_value(resume.samples)), logpsi
    )
    np.testing.assert_allclose(global_values(resume.sample_weights), probabilities)
    np.testing.assert_array_equal(global_values(resume.sample()[0]), next_draw)
    resume.load(path, sampler_mode="restart", sampler_seed=172)
    # A restart discards cached results, preserves the wavefunction, and uses the new seed.
    assert (
        resume._samples is None
        and int(global_values(resume.sampler_state.n_steps)) == 0
    )
    np.testing.assert_array_equal(
        global_values(resume.log_value(resume.samples)),
        global_values(source.log_value(resume.samples)),
    )
    restarted = global_values(resume.samples)
    resume.load(path, sampler_mode="restart", sampler_seed=172)
    np.testing.assert_array_equal(global_values(resume.samples), restarted)
