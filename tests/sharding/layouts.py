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


"""Check global layouts, replica counts and every locally owned piece of an array."""

from contextlib import contextmanager

import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.config import config
from neuralqx.jax.tensor_parallel import tensor_mesh


@contextmanager
def execution(*, samples=True, operators=False, tensor=1, **options):
    settings = {
        "sample_sharding_enabled": samples,
        "operator_sharding_enabled": operators,
        "network_sharding_enabled": tensor > 1,
        "mesh_tensor_axis_size": tensor if tensor > 1 else None,
        **options,
    }
    with config.patch(settings):
        yield


def work_mesh(reverse=False):
    devices = np.asarray(jax.devices())
    return Mesh(devices[::-1] if reverse else devices, ("chains",))


@contextmanager
def process_boundary_mesh():
    """Use a tensor group spanning ranks or split all three independent axes."""
    assert jax.process_count() == 2
    local = jax.local_device_count()
    samples, terms = {3: (3, 1), 4: (2, 2)}[local]
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=samples,
        mesh_operator_axis_size=terms,
    ):
        mesh = tensor_mesh()
        assert mesh.devices.shape == (samples, terms, 2)
        if local == 3:
            groups = mesh.devices.reshape(-1, 2)
            assert any(a.process_index != b.process_index for a, b in groups)
        yield mesh


def place(values, mesh, *axes):
    return jax.device_put(values, NamedSharding(mesh, P(*axes)))


def check_slices(actual, expected, *, partitions, atol=0, rtol=0):
    """Match values by global index and count distinct slices independently of replication."""
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    assert len(actual.sharding.device_set) == jax.device_count()
    indices = actual.sharding.devices_indices_map(actual.shape)
    groups = {tuple((s.start, s.stop, s.step) for s in ix) for ix in indices.values()}
    assert len(groups) == partitions
    assert len(actual.addressable_shards) == jax.local_device_count()
    for shard in actual.addressable_shards:
        np.testing.assert_allclose(
            shard.data, expected[shard.index], atol=atol, rtol=rtol
        )


def needs_tensor_group():
    if jax.device_count() < 4 or jax.device_count() % 2:
        pytest.skip("requires a sample axis and a two-device tensor group")
