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


"""A workload's logical batch multiplicity excludes tensor replicas."""

import numpy as np
import pytest

import jax
from jax.sharding import Mesh
from neuralqx.utils.typing.distributed import DistributedAxis as A
from neuralqx.utils.typing.distributed import DistributedLayoutKind as L
from neuralqx.utils.typing.distributed import DistributedPhase as Phase
from neuralqx.utils.typing.distributed import DistributedPlan as Plan


@pytest.mark.parametrize("layout", list(L))
def test_public_workload_descriptor_counts_only_independent_batch_slices(layout):
    n = jax.local_device_count()
    mesh = Mesh(np.array(jax.local_devices()).reshape(1, n), ("sample", "operator"))
    plan = Plan(
        Phase.GRADIENT_FORCE,
        layout,
        mesh,
        axis_names=((A.SAMPLES, "sample"), (A.OPERATORS, "operator")),
        axis_partitions=((A.SAMPLES, 1), (A.OPERATORS, n)),
        batch_axes=("sample", "operator"),
    )
    assert plan.sample_partitions == (1 if layout is L.TENSOR else n)
    assert plan.uses_sample_axis == (layout is not L.TENSOR and n > 1)
    assert plan.mode == ("operator_only" if layout is L.OPERATOR else layout.value)
    assert plan.sample_axis == "sample" and plan.operator_axis == "operator"
    assert plan.operator_partitions == n and plan.partitions(A.TENSOR) == 1
    assert plan.require_mesh() is mesh and plan.metadata() == {
        "phase": "gradient_force",
        "layout": layout.value,
        "axis_names": {"samples": "sample", "operators": "operator"},
        "axis_partitions": {"samples": 1, "operators": n},
    }


def test_disabled_plan_identifies_unavailable_axes_and_mesh():
    plan = Plan.disabled(Phase.SAMPLING)
    assert (
        plan.mode == "disabled"
        and plan.sample_axis is None
        and not plan.uses_sample_axis
    )
    with pytest.raises(KeyError):
        _ = plan.operator_axis
    with pytest.raises(ValueError):
        plan.require_mesh()
