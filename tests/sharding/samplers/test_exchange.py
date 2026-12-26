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


"""Detailed balance for rare weighted cluster moves and constrained exchanges."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import PartitionSpec as P
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.sampler import ExchangeRule
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler.rules.exchange.kernel import exchange_batch_spmd
from tests.samplers.reference import path_graph
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

from .reference import independent_step

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_conditional_rare_move_has_the_exact_hastings_ratio_on_each_device(
    scale, monkeypatch
):
    mesh = work_mesh()

    def choose_second(key, logits, **kwargs):
        return jnp.ones(logits.shape[:-1], dtype=jnp.int32)

    monkeypatch.setattr(jax.random, "categorical", choose_second)
    r = ExchangeRule(clusters=[(0, 1), (1, 2)], probabilities=[1e9 * scale, scale])
    rows = np.tile([[0, 1, 0], [0, 0, 1]], (jax.device_count(), 1))

    def move(x):
        return exchange_batch_spmd(
            site_i=r.site_i,
            site_j=r.site_j,
            incident_clusters=r.incident_clusters,
            incident_valid=r.incident_valid,
            probabilities=r.probabilities,
            key=jax.random.key(42),
            sigma=x,
        )

    y, ratio = jax.shard_map(
        move, mesh=mesh, in_specs=P("chains"), out_specs=(P("chains"), P("chains"))
    )(place(rows, mesh, "chains", None))
    check_slices(
        y, rows.reshape(-1, 2, 3)[:, ::-1].reshape(-1, 3), partitions=jax.device_count()
    )
    check_slices(
        ratio,
        np.tile([np.log1p(1e9), -np.log1p(1e9)], jax.device_count()),
        partitions=jax.device_count(),
        atol=2e-6,
    )


@pytest.mark.parametrize("weighted", [False, True])
def test_forbidden_global_swap_keeps_its_probability_as_a_self_transition(weighted):
    with execution():
        constraint = CallableDiscreteConstraint(lambda x: x[..., 0] != 2)
        h = HomogeneousDiscreteHilbert(
            path_graph(3), LocalRange(0, 1, 3), constraint=constraint
        )
        from itertools import permutations

        basis = np.array([p for p in permutations(range(3)) if p[0] != 2])
        weights = (1, 3) if weighted else (1, 1)
        pairs = ((0, 1), (1, 2))
        q = np.zeros((len(basis), len(basis)))
        lookup = {tuple(row): j for j, row in enumerate(basis)}
        for i, row in enumerate(basis):
            for (a, b), w in zip(pairs, weights, strict=True):
                target = row.copy()
                target[a], target[b] = row[b], row[a]
                q[i, lookup.get(tuple(target), i)] += w / sum(weights)
        sampler = MetropolisExchange(
            h,
            clusters=pairs,
            probabilities=weights if weighted else None,
            n_chains_per_device=len(basis) * 768,
            reset_chains=True,
            sweep_size=1,
        )
        independent_step(sampler, basis, [(1.0, q)], 247, 768)
