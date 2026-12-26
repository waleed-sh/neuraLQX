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


"""Validate actual array ownership and planner requests for every combination of axes."""

from math import prod

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax import distributed as dist
from neuralqx.jax import mesh as meshes
from neuralqx.jax import sharding as shards
from neuralqx.jax.mesh.config import mesh_config
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import work_mesh
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES
from tests.sharding.nn.expectations import mode_context

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_sample_placement_allocations_and_random_streams_track_real_ownership(mode):
    n = jax.device_count()
    host = np.arange(n * 6, dtype=np.int32).reshape(n * 2, 3)
    with mode_context(mode) as width:
        sample, _, network = mode
        parts = n // width if sample else 1
        assert shards.sample_partition_count() == parts
        assert shards.can_shard_samples(len(host)) == (parts > 1)
        assert not shards.can_shard_samples(1)
        x = shards.place_sample_batch(jnp.asarray(host))
        zero = shards.make_sample_zeros(host.shape, jnp.int32)
        keys = shards.shard_sample_keys(jax.random.key(345), len(host))
        expected_keys = np.asarray(
            jax.random.key_data(jax.random.split(jax.random.key(345), len(host)))
        )
        compiled = jax.jit(lambda y: shards.place_sample_batch(y) + 1)(x)
        for actual, expected in (
            (x, host),
            (compiled, host + 1),
            (zero, np.zeros_like(host)),
            (jax.random.key_data(keys), expected_keys),
        ):
            if sample or network:
                check_slices(actual, expected, partitions=parts)
            else:
                np.testing.assert_array_equal(actual, expected)
        assert shards.is_jax_array(x) and not shards.is_distributed_array(x)
        assert shards.is_sharded_array(x) == (sample or network)
        if parts > 1:
            uneven = shards.place_sample_batch(jnp.asarray(host[:-1]))
            np.testing.assert_array_equal(uneven, host[:-1])
            assert not shards.is_sharded_array(uneven)
            assert (
                shards.make_sample_zeros((len(host) - 1,), jnp.int16).dtype == jnp.int16
            )


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_each_phase_chooses_only_available_work_axes_and_honours_disable(mode):
    n = jax.device_count()
    with mode_context(mode):
        sample, operator, tensor = mode
        logical = tuple(
            name
            for name, enabled in zip(
                ("samples", "operators", "tensor"), mode, strict=True
            )
            if enabled
        )
        assert mesh_config().active_axes == logical
        assert meshes.operator_partition_axis_names() == tuple(
            meshes.logical_axis_name(a) for a in logical if a != "tensor"
        )
        for phase in dist.DistributedPhase:
            w = dist.DistributedWorkload(sample_count=2 * n, operator_costs=(2, 3, 5))
            disabled = dist.DistributedWorkload(
                dist.DistributionRequest.DISABLED, 2 * n, (2, 3, 5)
            )
            assert dist.plan_distributed_execution(phase, disabled) is None
            plan = dist.plan_distributed_execution(phase, w)
            if phase == dist.DistributedPhase.NETWORK_APPLY:
                expected = tensor
            elif phase == dist.DistributedPhase.OPERATOR_LOCAL_VALUES:
                expected = operator and (
                    not tensor
                    or tensor_mesh().shape[meshes.logical_axis_name("operators")] > 1
                )
            else:
                expected = sample or tensor
            assert (plan is not None) == expected
            if plan is not None:
                assert set(plan.mesh.devices.flat) == set(jax.devices())
                assert plan.phase == phase
                if phase == dist.DistributedPhase.OPERATOR_LOCAL_VALUES:
                    slots = np.asarray(plan.term_indices)
                    np.testing.assert_array_equal(np.sort(slots[slots < 3]), [0, 1, 2])
        if operator:
            with pytest.raises(ValueError, match="costs"):
                plan_operator_dispatch((), sample_count=n, enabled=True)
        if tensor and sample:
            uneven = dist.plan_distributed_execution(
                dist.DistributedPhase.GRADIENT_FORCE,
                dist.DistributedWorkload(sample_count=1),
            )
            if n > tensor_mesh().shape[meshes.logical_axis_name("tensor")]:
                assert uneven.batch_axes == ()


@pytest.mark.parametrize(
    "spec,ndim,valid",
    [
        (P("chains"), 3, True),
        (P(), 2, True),
        (P(None, "chains"), 2, False),
        (P("chains", None, None), 2, False),
    ],
)
def test_connected_layout_preserves_only_complete_configuration_axes(spec, ndim, valid):
    mesh = work_mesh()
    sharding = NamedSharding(mesh, spec)
    xp, mels = shards.connected_output_shardings(sharding, ndim)
    if not valid:
        assert (xp, mels) == (None, None)
    else:
        padded = tuple(spec) + (None,) * (ndim - len(spec))
        assert xp.mesh == mels.mesh == mesh
        assert xp.spec == P(*padded[:-1], None, None) and mels.spec == P(
            *padded[:-1], None
        )


def test_custom_axis_names_and_reordered_devices_are_used_by_the_public_mesh():
    n = jax.device_count()
    with execution(
        operators=True, mesh_sample_axis_name="draws", mesh_operator_axis_name="terms"
    ):
        mesh = meshes.create_device_mesh(devices=jax.devices()[::-1])
        assert tuple(mesh.devices.flat) == tuple(reversed(jax.devices()))
        assert mesh.axis_names == ("draws", "terms") and prod(mesh.shape.values()) == n
        assert shards.sample_axis_name() == "draws"
        expected = np.arange(n * 3).reshape(n, 3)
        check_slices(
            shards.place_operator_batch(jnp.asarray(expected)), expected, partitions=n
        )
        spec = meshes.operator_batch_sharding().spec
        assert spec == P(("draws", "terms"), None)
        assert shards.place_operator_batch(expected) is expected
        with pytest.raises(ValueError, match="at least one axis"):
            shards.sample_partition_spec(0)


@pytest.mark.parametrize(
    "samples,operators", [(False, False), (True, False), (False, True), (True, True)]
)
def test_automatic_tensor_groups_tile_the_devices_and_persist_across_phases(
    samples, operators
):
    with execution(
        samples=samples, operators=operators, tensor=2, mesh_tensor_axis_size=None
    ):
        mesh = tensor_mesh()
        assert meshes.create_device_mesh() is mesh
        s, o, t = mesh.devices.shape
        assert s * o * t == jax.device_count() and t >= 2
        assert samples or s == 1
        assert operators or o == 1
        assert shards.sample_mesh() is mesh
        plan = dist.plan_distributed_execution(dist.DistributedPhase.NETWORK_APPLY)
        assert plan.mesh is mesh


@pytest.mark.parametrize("size", [None, 0, 1])
def test_unknown_or_indivisible_sample_work_still_assigns_each_operator_exactly_once(
    size,
):
    with execution(operators=True):
        plan = plan_operator_dispatch((5,), sample_count=size, enabled=True)
        assert plan.operator_partitions == jax.device_count()
        assert plan.sample_partitions == 1
        slots = np.asarray(plan.term_indices)
        assert np.count_nonzero(slots == 0) == 1
        assert np.count_nonzero(slots == 1) == jax.device_count() - 1


@pytest.mark.parametrize("tensor", [False, True])
@pytest.mark.parametrize("tail", [-1, 0, 1])
def test_padded_term_contraction_counts_every_physical_action_once_across_replicas(
    tensor, tail
):
    n = jax.device_count()
    if tensor and (n < 4 or n % 2):
        pytest.skip("requires independent tensor and operator workers")
    workers = n // 2 if tensor else n
    with execution(samples=False, operators=True, tensor=2 if tensor else 1):
        terms = workers + tail
        targets = np.arange(terms * 2 * 3, dtype=np.int32).reshape(terms, 2, 3) % 5
        weights = (np.arange(terms * 2, dtype=np.float32).reshape(terms, 2) - 1.5) * (
            1 + 0.5j
        )
        xp, mels = shards.place_operator_terms(targets, weights, enabled=None)
        pad = (-terms) % workers
        check_slices(
            xp,
            np.pad(targets, ((0, pad), (0, 0), (0, 0)), mode="edge"),
            partitions=workers,
        )
        check_slices(mels, np.pad(weights, ((0, pad), (0, 0))), partitions=workers)
        total = jax.jit(lambda y, w: (w * (y.sum(-1) + 1)).sum(0))(xp, mels)
        check_slices(
            total, (weights * (targets.sum(-1) + 1)).sum(0), partitions=1, atol=1e-5
        )
