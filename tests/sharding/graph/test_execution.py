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


"""Graph-derived flux sectors on partitioned batches and independent ranks."""

import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from tests.graph.reference import oriented_flux_sector
from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.integration
@pytest.mark.jaxjit
@pytest.mark.multidevice
def test_sharded_flux_sector_matches_each_host_reference_slice():
    space, states, allowed = oriented_flux_sector()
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
@pytest.mark.parametrize(
    "local_devices", [1, 2], ids=["one-device-per-rank", "two-devices-per-rank"]
)
def test_two_processes_agree_on_oriented_loop_and_gather_distinct_fluxes(
    tmp_path, local_devices
):
    run_cpu_cluster(
        "tests.sharding.graph._distributed_worker",
        tmp_path,
        local_devices=local_devices,
    )
