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


"""Verify numerical fallbacks on plain, single-device, and traced inputs."""

from decimal import Decimal
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import PartitionSpec as P
from neuralqx.jax import sharding as shards
from neuralqx.jax.mesh import named_sharding
from neuralqx.jax.mesh import operator_batch_sharding
from neuralqx.jax.random import split_key
from neuralqx.jax.sharding.operators.dispatch import sharded_operator_term_values
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.sharding.operators.squared import squared_term_plan
from tests.infrastructure.serial import serial_execution as serial_execution
from tests.sharding.layouts import execution


def test_disabled_and_unsupported_operators_return_to_the_generic_estimator():
    args = (None, {}, (), jnp.array([[1]]))
    opts = dict(
        chunk_size=None, operator_streaming=False, operator_streaming_chunk_size=None
    )
    assert sharded_operator_term_values(*args, enabled=False, **opts) is None
    with pytest.raises(ValueError, match="at least one"):
        sharded_operator_term_values(*args, enabled=True, **opts)
    term = SimpleNamespace(operator=object(), coefficient=1.0)
    assert (
        sharded_operator_term_values(None, {}, (term,), args[-1], enabled=True, **opts)
        is None
    )
    assert squared_term_plan((object(),), 1, enabled=True) is None
    assert squared_term_plan((object(), object()), 1, enabled=True) is None


def test_enabled_parallel_policies_preserve_one_worker_semantics():
    if jax.device_count() != 1:
        pytest.skip("requires a single global device")
    for network in (False, True):
        with execution(
            operators=True, network_sharding_enabled=network, mesh_tensor_axis_size=1
        ):
            assert plan_operator_dispatch((1, 2), sample_count=3, enabled=True) is None
            assert shards.sample_partition_count() == 1
            a = jnp.arange(6).reshape(3, 2)
            np.testing.assert_array_equal(shards.place_sample_batch(a), a)


def test_unsliced_arrays_keep_their_shapes_and_plain_metadata_stays_on_the_host():
    host = np.arange(6).reshape(3, 2)
    assert not shards.is_jax_array(host) and not shards.is_sharded_array(host)
    assert (
        not shards.is_distributed_array(host)
        and shards.place_sample_batch(host) is host
    )
    assert named_sharding(P()) is None and operator_batch_sharding() is None
    assert shards.sample_mesh() is None
    samples = jnp.asarray(host)
    assert shards.place_operator_batch(samples) is samples
    xp, mels = samples[:, None, :], samples[:, :1]
    for x in (host, samples):
        a, b = shards.place_connected_outputs(x, xp, mels)
        assert a is xp and b is mels
    for enabled in (False, None, True):
        a, b = shards.place_operator_terms(xp, mels, enabled=enabled)
        np.testing.assert_array_equal(a, xp)
        np.testing.assert_array_equal(b, mels)
    assert shards.operator_axis_partition_count(P(None), {}) == 1
    assert shards.operator_axis_partition_count(P(("x", "y")), {"x": 2, "y": 3}) == 6


@pytest.mark.jaxjit
def test_traced_inputs_flow_through_connectivity_without_requiring_concrete_shardings():
    def model(x):
        y = shards.place_operator_batch(x)
        xp, mels = shards.place_connected_outputs(y, y[:, None, :], y[:, :1])
        return xp[:, 0] * mels

    x = jnp.arange(6).reshape(3, 2)
    np.testing.assert_array_equal(
        jax.jit(model)(x), np.asarray(x) * np.asarray(x)[:, :1]
    )


def test_scalar_seed_coercion_accepts_numeric_scalar_protocol():
    np.testing.assert_array_equal(
        jax.random.key_data(split_key(Decimal(3))), jax.random.key_data(split_key(3))
    )
