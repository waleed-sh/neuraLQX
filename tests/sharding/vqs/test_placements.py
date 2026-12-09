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


"""Connectivity follows sample ownership and model evaluation preserves tensor partitions."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.vqs.estimators.sharded import local_model_layout
from neuralqx.vqs.estimators.sharded import prepare_sharded_connections
from neuralqx.vqs.estimators.sharded import sample_layout
from tests.operators.reference import matrices
from tests.sharding.layouts import check_slices

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def test_layout_selection_distinguishes_sample_tensor_and_replica_axes():
    n = jax.local_device_count()
    mesh = Mesh(np.array(jax.local_devices()), ("devices",))
    data = np.arange(4 * n, dtype=np.int32).reshape(4, n)
    rep = NamedSharding(mesh, P())
    columns = jax.device_put(data, NamedSharding(mesh, P(None, "devices")))
    samples = jax.device_put(np.arange(2 * n), NamedSharding(mesh, P("devices")))
    assert sample_layout(data) is None and sample_layout(columns) is None
    assert sample_layout(jax.device_put(data, rep), allow_replicas=True) == rep
    assert local_model_layout(samples, {"a": columns}) is None
    assert (
        local_model_layout(samples, {"a": jax.device_put(data, rep)})
        == samples.sharding
    )

    def layout_under_trace(x):
        return (
            sample_layout(x) is None and local_model_layout(samples, {"x": x}) is None
        )

    assert jax.jit(layout_under_trace)(jnp.array(1.0))


@pytest.mark.parametrize("replicate", [False, True])
def test_prepared_edges_keep_global_owner_offsets_after_different_local_sparsities(
    replicate,
):
    a, _, _ = matrices()
    devices = jax.local_devices()
    replicas = 2 if replicate and len(devices) % 2 == 0 else 1
    mesh = Mesh(np.array(devices).reshape(-1, replicas), ("batch", "replica"))
    groups = mesh.shape["batch"]
    labels = np.sort(np.arange(groups * 6, dtype=np.int32) % 3)
    x = jax.device_put(labels[:, None], NamedSharding(mesh, P("batch")))

    def prepare(op, local):
        states, weights = op.get_conn_padded(local)
        rows, cols = np.nonzero(np.asarray(weights))
        return states[rows, cols], weights[rows, cols], jnp.asarray(rows, jnp.int32)

    targets, weights, owners = prepare_sharded_connections(a, x, prepare)
    active = np.asarray(weights) != 0
    actual = np.zeros((len(labels), 3), dtype=complex)
    np.add.at(
        actual,
        (np.asarray(owners)[active], np.asarray(targets)[active, 0]),
        np.asarray(weights)[active],
    )
    np.testing.assert_allclose(actual, np.asarray(a.matrix)[labels])
    check_slices(weights, np.asarray(weights), partitions=groups)
