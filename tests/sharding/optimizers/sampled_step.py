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


"""A sampled stochastic reconfiguration step with an independent global histogram."""

import jax.numpy as jnp
import numpy as np
import optax

import jax
from neuralqx.optimizer import SR
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels


def log_psi(p, x):
    return x[..., 0] * p["w"][0].sum() + p["w"][1].sum()


def check_sampled_steps(tensor):
    h = levels(2)
    op = MatrixRows(h, jnp.asarray(np.diag([0.0, 1.7])), hermitian=True)
    state = VariationalState(
        sampler=MetropolisLocal(h, n_chains_per_device=32),
        apply_fn=log_psi,
        parameters={"w": jnp.array([[0.05, 0.28], [-0.1, 0.07]])},
        n_samples=1024,
        n_discard_per_chain=12,
        seed=151,
    )
    sr = SR(qgt=qgt_onthefly, solver=solver.cg, diag_shift=0.25, mode="real")
    opt = optax.sgd(0.06)
    opt_state = opt.init(state.parameters)
    exact_table = np.array([[0.05, 0.28], [-0.1, 0.07]])
    for i in range(2):
        x, _ = state.sample()
        # Each unique chain partition gets exactly one vote across all ranks.
        totals = np.zeros(2, dtype=np.int32)
        for shard in x.addressable_shards:
            if shard.replica_id == 0:
                data = np.asarray(shard.data)
                totals += [int(data.sum()), data.size]
        if jax.process_count() > 1:
            from jax.experimental import multihost_utils

            totals = np.asarray(multihost_utils.process_allgather(totals)).sum(axis=0)
        assert totals[1] == x.size
        observed = totals[0] / totals[1]
        theory = 1 / (1 + np.exp(-2 * exact_table[0].sum()))
        assert abs(observed - theory) < 0.11
        stats, force = state.expect_and_grad(op)
        np.testing.assert_allclose(stats.mean, 1.7 * observed, atol=5e-6)
        var = observed * (1 - observed)
        features = np.array([1.0, 1.0, 0.0, 0.0])
        expected = np.linalg.solve(
            var * np.outer(features, features) + 0.25 * np.eye(4),
            2 * 1.7 * var * features,
        ).reshape(2, 2)
        update = sr(state, force, step=i)["w"]
        for shard in update.addressable_shards:
            np.testing.assert_allclose(shard.data, expected[shard.index], atol=2e-5)
        step, opt_state = opt.update({"w": update}, opt_state, state.parameters)
        state.parameters = optax.apply_updates(state.parameters, step)
        exact_table -= 0.06 * expected
        assert 1 / (1 + np.exp(-2 * exact_table[0].sum())) < theory
        if tensor > 1:
            assert not state.parameters["w"].sharding.is_fully_replicated
