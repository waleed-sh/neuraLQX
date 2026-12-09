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


"""Check collective transposition, global resharding, and connected batches by owned slice."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax import sharding as shards
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.jax.sharding.arrays import place_global_array
from neuralqx.jax.sharding.arrays import with_weak_type
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import work_mesh


def check_collective(mesh, axis):
    n = int(mesh.shape[axis])
    full = np.arange(6 * n, dtype=np.float32).reshape(n * 2, 3) / 7 - 2
    placement = NamedSharding(mesh, P(axis, None))
    replica = NamedSharding(mesh, P())
    x = place_global_array(jnp.asarray(full), placement)
    weights = np.array([-0.45, 0.2, 1.3], np.float32)
    w = place_global_array(jnp.asarray(weights), replica)

    def local(q, data):
        # Distinct rows contribute distinct forces to the shared coefficients.
        q = varying_over(q, axis)
        return jax.lax.psum(jnp.sum((data @ q) ** 2), axis)

    energy = shard_map(local, mesh=mesh, in_specs=(P(), P(axis, None)), out_specs=P())
    y, (dw, dx) = jax.jit(jax.value_and_grad(energy, argnums=(0, 1)))(w, x)
    product = full @ weights
    check_slices(y, np.sum(product**2), partitions=1, atol=6e-4, rtol=2e-6)
    check_slices(dw, 2 * full.T @ product, partitions=1, atol=6e-4, rtol=2e-6)
    check_slices(dx, 2 * product[:, None] * weights, partitions=n, atol=1e-5, rtol=2e-6)
    assert shards.is_distributed_array(x) == (jax.process_count() > 1)
    joined = place_global_array(x, replica)
    check_slices(joined, full, partitions=1)
    check_slices(place_global_array(joined, placement), full, partitions=n)
    scalar = place_global_array(jnp.asarray(2.0), replica)
    assert scalar.weak_type
    assert with_weak_type(scalar, True) is scalar
    strong = with_weak_type(scalar, False)
    assert not strong.weak_type and strong.dtype == scalar.dtype
    assert with_weak_type(strong, True).weak_type
    check_slices(strong, 2.0, partitions=1)


def check_connected_placement():
    n = jax.device_count()
    host = np.arange(4 * n, dtype=np.int32).reshape(2 * n, 2)
    with execution(operators=True):
        states = shards.place_operator_batch(jnp.asarray(host))
        check_slices(states, host, partitions=n)
        # A custom kernel can produce complete local outputs before placement.
        targets = np.stack((host, host[:, ::-1]), axis=1)
        weights = host.astype(np.float32) * np.array([0.5, -0.25], np.float32)
        xp, mels = shards.place_connected_outputs(
            states, jnp.asarray(targets), jnp.asarray(weights)
        )
        check_slices(xp, targets, partitions=n)
        check_slices(mels, weights, partitions=n)
        assert shards.place_operator_batch(states) is states
        np.testing.assert_array_equal(
            shards.place_operator_batch(jnp.asarray(host[:-1])), host[:-1]
        )
    with execution(samples=False):
        check_collective(work_mesh(reverse=True), "chains")


def check_rank_local_rows():
    """Only the owning process supplies each row before a cross-rank reshard."""
    devices = jax.devices()
    mesh = work_mesh()
    layout = NamedSharding(mesh, P("chains"))
    local = jax.local_device_count()
    rank = jax.process_index()
    values = np.arange(2 * local, dtype=np.int32) + 100 * rank
    expected = np.concatenate(
        [
            np.arange(2 * local, dtype=np.int32) + 100 * r
            for r in range(jax.process_count())
        ]
    )
    distributed = jax.make_array_from_process_local_data(
        layout, values, (2 * len(devices),)
    )
    check_slices(distributed, expected, partitions=len(devices))
    swapped = place_global_array(
        distributed, NamedSharding(work_mesh(reverse=True), P("chains"))
    )
    check_slices(swapped, expected, partitions=len(devices))
    check_slices(jax.jit(jnp.sum)(swapped), expected.sum(), partitions=1)
