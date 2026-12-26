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


"""One-step transition matrices measured independently on every sample partition."""

from itertools import permutations

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert.su2.proposals.metropolis import _choose_family
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.sharding import sample_mesh
from neuralqx.jax.sharding import sample_partition_spec
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import MetropolisSU2
from neuralqx.sampler import MetropolisU1Gauge
from neuralqx.sampler import SU2ExchangeRule
from tests.samplers.reference import exchange_matrix
from tests.samplers.reference import levels
from tests.samplers.reference import log_model
from tests.samplers.reference import path_graph
from tests.samplers.reference import single_site_proposal
from tests.samplers.rules.su2_reference import component_matrix
from tests.samplers.rules.su2_reference import dipole_states
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .reference import independent_step

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]

FAMILIES = ("loop", "edge", "vertex", "global", "exchange")
A, B, C = (0, 0, 0), (1, 0, 0), (0, 1, 0)


@pytest.mark.parametrize(
    "kind",
    [
        "local",
        "neighbor",
        "exchange",
        "weighted-exchange",
        "functional",
        "u1-adjacent",
        "u1-independent",
    ],
)
@pytest.mark.parametrize("seed", [12, 193])
@pytest.mark.parametrize("tensor", [1, 2])
def test_transition_law_for_each_chain_partition(kind, seed, tensor):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        if kind in ("local", "neighbor"):
            basis, q = single_site_proposal([(-1, 2, 4), (0, 1)], kind)
            space = HeterogeneousHilbert(
                path_graph(2),
                HeterogeneousLocalSpace(edge_spaces={0: (-1, 2, 4), 1: (0, 1)}),
            )
            factory = MetropolisLocal if kind == "local" else MetropolisNeighbor
            options = {}
        elif "exchange" in kind:
            basis = np.array(sorted(set(permutations((0, 0, 1, 1)))))
            pairs = [(0, 1), (1, 0), (1, 2), (2, 3), (3, 0)]
            weights = [1, 3, 2, 1, 4] if kind == "weighted-exchange" else [1] * 5
            space, factory = levels(2, 4), MetropolisExchange
            q = exchange_matrix(basis, pairs, weights)
            options = dict(
                clusters=pairs,
                probabilities=weights if kind == "weighted-exchange" else None,
            )
        elif kind == "functional":

            def rotate(s, apply, params, state, key, x):
                forward = jax.random.bernoulli(key, 0.75, (len(x),))
                return (x + jnp.where(forward, 1, -1)[:, None]) % 3, jnp.where(
                    forward, -jnp.log(3.0), jnp.log(3.0)
                )

            basis = np.arange(3)[:, None]
            q = 0.75 * np.roll(np.eye(3), 1, axis=1) + 0.25 * np.roll(
                np.eye(3), -1, axis=1
            )
            space, factory, options = (
                levels(3),
                MetropolisSampler,
                dict(rule=FunctionalRule(rotate)),
            )
        else:
            space = U1GaugeInvariantHilbert(
                Graph([(A, B), (C, B), (C, A)]), cutoff=1, auto_constraint=True
            )
            basis = np.arange(-1, 2)[:, None] * np.array([[1, -1, 1]])
            adjacent = kind == "u1-adjacent"
            q = (np.ones((3, 3)) - np.eye(3)) / 2 if adjacent else np.ones((3, 3)) / 3
            factory, options = MetropolisU1Gauge, dict(adjacency=adjacent)
        replicates = 512
        sampler = factory(
            space,
            n_chains_per_device=len(basis) * replicates,
            reset_chains=True,
            sweep_size=1,
            **options,
        )
        independent_step(sampler, basis, [(1.0, q)], seed, replicates)


@pytest.mark.parametrize("family", [*FAMILIES, "mixture", "exchange-rule"])
@pytest.mark.parametrize("sector", [None, (1, 1, 1, 1)])
@pytest.mark.parametrize("tensor", [1, 2])
def test_spin_recoupling_law_on_every_shard(family, sector, tensor):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        n = 4
        basis = dipole_states(n, 1, sector)
        space = SU2Hilbert(Graph([(A, B, k) for k in range(n)]), two_j_max=1)
        replicates = 384
        options = dict(
            n_chains_per_device=len(basis) * replicates, reset_chains=True, sweep_size=1
        )
        if family == "exchange-rule":
            sampler = MetropolisSampler(space, rule=SU2ExchangeRule(), **options)
            pieces = [(1.0, component_matrix(basis, n, 1, sector, "exchange"))]
        else:
            # The public ergodic mixture requires positive global weight. Give
            # that move one tenth of the mass when isolating another family.
            weights = (
                [0.2] * 5
                if family == "mixture"
                else [
                    0.9 * float(f == family) + 0.1 * float(f == "global")
                    for f in FAMILIES
                ]
            )
            sampler = MetropolisSU2(
                space,
                weights=weights,
                edge_parity=sector,
                coherent_loop_probability=0.4,
                stay_probability=0.125,
                **options,
            )
            pieces = [
                (0.875 * w, component_matrix(basis, n, 1, sector, f, coherence=0.4))
                for w, f in zip(weights, FAMILIES, strict=True)
                if w
            ]
            pieces.append((0.125, np.eye(len(basis))))
        independent_step(sampler, basis, pieces, 371, replicates)


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize(
    "weights", [(0.0, 0.3, 0.0, 0.5, 0.0, 0.2), (0.15, 0.12, 0.23, 0.17, 0.19, 0.14)]
)
@pytest.mark.installed_wheel
def test_fixed_keys_preserve_weighted_family_draws_including_disabled_moves(
    tensor, weights
):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        n = jax.device_count() // tensor
        keys = jax.random.split(jax.random.key(93), n)
        p = jnp.asarray(weights)
        expected = np.stack([jax.random.choice(k, 6, shape=(513,), p=p) for k in keys])
        draw = shard_map(
            lambda k: _choose_family(k[0], p, 513)[None],
            mesh=sample_mesh(),
            in_specs=sample_partition_spec(1),
            out_specs=sample_partition_spec(2),
        )
        actual = jax.jit(draw)(place_sample_batch(keys))
        check_slices(actual, expected, partitions=n)
        assert np.all(np.asarray(weights)[expected] > 0)


@pytest.mark.parametrize("weights", [None, (3.0,)])
def test_swapping_distinct_site_domains_cannot_leave_the_hilbert_space(weights):
    with execution():
        space = HeterogeneousHilbert(
            path_graph(2), HeterogeneousLocalSpace(edge_spaces={0: (0, 1), 1: (3, 4)})
        )
        sampler = MetropolisExchange(
            space,
            clusters=[(0, 1)],
            probabilities=weights,
            sweep_size=1,
            n_chains_per_device=8,
        )
        x, _ = sampler.sample(log_model, jnp.zeros(2), key=88, chain_length=2)
        assert np.all(np.isin(np.asarray(x)[..., 0], [0, 1]))
        assert np.all(np.isin(np.asarray(x)[..., 1], [3, 4]))


def test_immovable_heavy_pair_leaves_the_relative_light_exchange_law_intact():
    with execution():
        pairs = [(0, 1), (2, 3), (3, 4)]
        basis = np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0]])
        sampler = MetropolisExchange(
            levels(2, 5),
            clusters=pairs,
            probabilities=[1e280, 1e-280, 3e-280],
            n_chains_per_device=len(basis) * 1024,
            reset_chains=True,
            sweep_size=1,
        )
        independent_step(
            sampler, basis, [(1.0, exchange_matrix(basis, pairs, [1, 1, 3]))], 93, 1024
        )
