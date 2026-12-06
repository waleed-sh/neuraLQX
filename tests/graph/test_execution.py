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


"""Exercise graph-derived Gauss constraints through their numerical consumers."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.graph import Graph
from neuralqx.hilbert import U1GaugeInvariantHilbert

from ..distributed import run_cpu_cluster


@pytest.fixture
def charge_sector():
    # Three parallel physical links with orientations +, -, + from a to b.
    a, b = (0, 0, 0), (2, 0, 0)
    graph = Graph([(a, b), (b, a), (a, b)])
    space = U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=1, auto_constraint=True
    )
    states = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.int32)
    allowed = (states[:, 0] - states[:, 1] + states[:, 2]) % 3 == 0
    return space, states, allowed


@pytest.mark.integration
@pytest.mark.jaxjit
def test_eager_jit_and_vmap_agree_with_enumerated_flux_sector(charge_sector):
    space, states, allowed = charge_sector
    # One independent Gauss relation leaves two free ternary charges.
    assert allowed.sum() == space.dimension == 3**2
    np.testing.assert_array_equal(space.is_valid(states), allowed)
    np.testing.assert_array_equal(jax.vmap(space.is_valid)(states), allowed)
    compiled = jax.jit(space.is_valid)
    np.testing.assert_array_equal(compiled(states), allowed)
    np.testing.assert_array_equal(compiled(states[::-1]), allowed[::-1])
    # A charge of 3 has zero flux modulo 3 but lies outside the local Hilbert space.
    assert not bool(compiled(jnp.array([3, 0, 0], dtype=jnp.int32)))


@pytest.mark.integration
@pytest.mark.jaxjit
@pytest.mark.multidevice
def test_sharded_flux_sector_matches_each_host_reference_slice(charge_sector):
    space, states, allowed = charge_sector
    mesh = Mesh(np.array(jax.local_devices()[:2]), ("samples",))
    # Offset the second block so a misplaced shard changes the answer.
    batch = np.concatenate((states, np.roll(states, 1, axis=0)))
    expected = np.concatenate((allowed, np.roll(allowed, 1)))
    placed = jax.device_put(batch, NamedSharding(mesh, PartitionSpec("samples", None)))
    layout = NamedSharding(mesh, PartitionSpec("samples"))
    mask = jax.jit(space.is_valid, out_shardings=layout)(placed)
    assert mask.sharding.is_equivalent_to(layout, ndim=1)
    assert len({shard.device for shard in mask.addressable_shards}) == 2
    for shard in mask.addressable_shards:
        np.testing.assert_array_equal(shard.data, expected[shard.index])
    np.testing.assert_array_equal(mask, expected)


@pytest.mark.integration
@pytest.mark.distributed
def test_two_processes_agree_on_oriented_loop_and_gather_distinct_fluxes(tmp_path):
    run_cpu_cluster("tests.graph._distributed_worker", tmp_path)
