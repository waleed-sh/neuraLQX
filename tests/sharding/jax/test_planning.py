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


"""Check distributed planning contracts independently of the available hardware."""

from math import ceil
from math import prod

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from neuralqx.jax import distributed as dist
from neuralqx.jax.mesh import create_device_mesh
from neuralqx.jax.mesh import infer_axis_sizes
from neuralqx.jax.mesh import logical_axis_name
from neuralqx.jax.sharding.operators.planning import scheduled_operator_term_indices


@pytest.mark.hypothesis
@given(st.lists(st.integers(0, 1000), min_size=1, max_size=24), st.integers(1, 8))
def test_scheduled_shards_preserve_every_contribution_once_and_only_pad_with_sentinel(
    costs, partitions
):
    slots = np.asarray(scheduled_operator_term_indices(tuple(costs), partitions))
    assert slots.dtype == np.int32 and slots.shape == (
        partitions * ceil(len(costs) / partitions),
    )
    real = slots[slots != len(costs)]
    np.testing.assert_array_equal(np.sort(real), np.arange(len(costs)))
    loads = np.r_[costs, 0][slots].reshape(partitions, -1).sum(axis=1)
    assert sum(loads) == sum(costs)
    if len(set(costs)) == 1:
        assert loads.max() - loads.min() <= max(costs)


@pytest.mark.parametrize("costs,parts", [((), 1), ((1,), 0), ((2, 1), -5)])
def test_invalid_schedules_have_no_device_work(costs, parts):
    with pytest.raises(ValueError):
        dist.schedule_balanced_slots(costs, parts)


@pytest.mark.hypothesis
@given(
    st.integers(1, 100),
    st.sampled_from(
        [
            ("samples",),
            ("operators", "samples"),
            ("operators", "tensor"),
            ("tensor", "operators", "samples"),
        ]
    ),
)
def test_inferred_mesh_uses_all_devices_and_honours_explicit_sizes(count, axes):
    sizes = infer_axis_sizes(axes, {}, device_count=count)
    assert set(sizes) == set(axes) and prod(sizes.values()) == count
    assert min(sizes.values()) >= 1
    for axis in axes:
        fixed = {axis: sizes[axis]}
        constrained = infer_axis_sizes(axes, fixed, device_count=count)
        assert constrained[axis] == sizes[axis] and prod(constrained.values()) == count


@pytest.mark.parametrize(
    "axes,sizes,count",
    [
        (("samples",), {}, 0),
        (("tensor",), {"tensor": -1}, 4),
        (("operators", "samples"), {"operators": 3}, 8),
        (("samples",), {"samples": 1}, 4),
    ],
)
def test_impossible_mesh_requests_are_rejected(axes, sizes, count):
    with pytest.raises(ValueError):
        infer_axis_sizes(axes, sizes, device_count=count)


def test_empty_mesh_and_unknown_logical_axis():
    assert infer_axis_sizes((), {}, device_count=7) == {}
    assert create_device_mesh(active_axes=()) is None
    assert create_device_mesh(active_axes=("samples",), devices=[]) is None
    with pytest.raises(ValueError, match="Unknown"):
        logical_axis_name("replicas")


def test_extension_planners_resolve_at_call_time_and_are_isolated_between_registries():
    phase = dist.DistributedPhase.GRADIENT_FORCE
    coord = dist.DistributedCoordinator()
    assert coord.planner_for(phase) is None and coord.plan(phase) is None

    @dist.distributed_planner(phase, coordinator=coord)
    def planner(registry, workload):
        assert registry is coord
        return workload.sample_count

    @dist.with_distributed_plan(
        phase,
        lambda n: dist.DistributedWorkload(sample_count=n),
        plan_kwarg="layout",
        coordinator=coord,
    )
    def observable(n, *, layout):
        return n, layout

    assert observable.__name__ == "observable" and observable(7) == (7, 7)
    assert coord.phases() == (phase,) and coord.planner_for(phase) is planner
    assert dist.plan_distributed_execution(phase, coordinator=coord) is None
    with pytest.raises(ValueError, match="already"):
        coord.register(phase)(planner)
    coord.register(phase, replace=True)(
        lambda registry, workload: 2 * workload.sample_count
    )
    assert observable(7) == (7, 14)
    assert dist.DEFAULT_COORDINATOR.planner_for(phase) is not planner
