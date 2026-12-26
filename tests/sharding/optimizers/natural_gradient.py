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


"""Stochastic reconfiguration for a four-state Hamiltonian with a known Born law."""

import jax.numpy as jnp
import numpy as np
import optax

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.optimizer import SR
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.sharding.layouts import check_slices


def amplitudes(params, configurations):
    return params["table"].reshape(4)[configurations[..., 0].astype(jnp.int32)]


def check_energy_step(build, method, tensor, *, scale=None):
    n = jax.device_count()
    h = levels(4)
    multiplicities = np.array([1, 2, 1, 4])
    prob = multiplicities / multiplicities.sum()
    energies = np.array([0.2, 0.8, -1.7, 1.3])
    table = np.log(np.sqrt(multiplicities)).reshape(2, 2)
    state = VariationalState(
        sampler=MetropolisLocal(h, n_chains=n),
        apply_fn=amplitudes,
        parameters={"table": jnp.asarray(table)},
        n_samples=8 * n,
        seed=93,
    )
    state.samples = place_sample_batch(
        jnp.asarray(
            np.repeat(np.arange(4), n * multiplicities).reshape(n, 8, 1), jnp.int32
        )
    )
    ham = MatrixRows(h, jnp.asarray(np.diag(energies)), hermitian=True)
    stats, force = state.expect_and_grad(ham)
    expected_force = 2 * prob * (energies - prob @ energies)
    metric = np.diag(prob) - np.outer(prob, prob) + 0.2 * np.eye(4)
    if scale is not None:
        metric += scale * np.diag(prob * (1 - prob))
    expected = np.linalg.solve(metric, expected_force).reshape(2, 2)
    np.testing.assert_allclose(stats.mean, prob @ energies, atol=6e-6)
    for shard in force["table"].addressable_shards:
        np.testing.assert_allclose(
            shard.data, expected_force.reshape(2, 2)[shard.index], atol=7e-6
        )
    sr = SR(qgt=build, solver=method, diag_shift=0.2, diag_scale=scale)
    update = sr(state, force, step=0)
    for shard in update["table"].addressable_shards:
        np.testing.assert_allclose(shard.data, expected[shard.index], atol=9e-6)
    opt = optax.sgd(0.07)
    step, _ = opt.update(update, opt.init(state.parameters), state.parameters)
    state.parameters = optax.apply_updates(state.parameters, step)
    new = table - 0.07 * expected
    if tensor > 1:
        check_slices(state.parameters["table"], new, partitions=tensor, atol=5e-6)
    else:
        for shard in state.parameters["table"].addressable_shards:
            np.testing.assert_allclose(shard.data, new[shard.index], atol=5e-6)
    weights = np.exp(2 * new.ravel())
    assert weights @ energies / weights.sum() < prob @ energies - 0.02
