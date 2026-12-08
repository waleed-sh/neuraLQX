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


"""Exercise physical basis masks across local shards and cooperating CPU processes."""

import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.graph import Graph
from neuralqx.hilbert import SU2GaugeInvariantHilbert
from tests.hilbert.reference import dipole_basis
from tests.hilbert.reference import product_states

from ..cluster import run_cpu_cluster


@pytest.mark.jaxjit
@pytest.mark.multidevice
@pytest.mark.installed_wheel
def test_each_local_shard_gets_the_correct_spin_network_membership():
    a, b = (0, 0, 0), (2, 0, 0)
    dipole = Graph([(a, b), (b, a), (a, b), (a, b)], is_planar=True)
    space = SU2GaugeInvariantHilbert(dipole, 1)
    physical = set(map(tuple, dipole_basis(1)))
    grid = product_states(*[(0, 1)] * 4, range(3), range(3)).astype(np.int32)
    expected = np.array([tuple(row) in physical for row in grid])
    mesh = Mesh(np.array(jax.local_devices()[:2]), ("samples",))
    layout = NamedSharding(mesh, PartitionSpec("samples"))
    placed = jax.device_put(grid, NamedSharding(mesh, PartitionSpec("samples", None)))
    mask = jax.jit(space.is_valid, out_shardings=layout)(placed)
    assert mask.sharding.is_equivalent_to(layout, ndim=1)
    assert len({shard.device for shard in mask.addressable_shards}) == 2
    for shard in mask.addressable_shards:
        np.testing.assert_array_equal(shard.data, expected[shard.index])
    assert np.count_nonzero(mask) == 11


@pytest.mark.distributed
@pytest.mark.parametrize(
    "local_devices", [1, 2], ids=["one-device-per-rank", "two-devices-per-rank"]
)
def test_two_processes_recover_full_spin_sector_multiplicities(tmp_path, local_devices):
    run_cpu_cluster(
        "tests.sharding.hilbert._distributed_worker",
        tmp_path,
        local_devices=local_devices,
    )
