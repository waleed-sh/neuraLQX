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


"""Independent term ownership, cost balancing, zero-contribution padding and opt-out."""

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.jax.sharding.operators.placement import place_operator_terms
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.sharding.operators.planning import scheduled_operator_term_indices
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution

pytestmark = [pytest.mark.multidevice]


@given(costs=st.lists(st.integers(1, 200), min_size=1, max_size=16))
def test_each_real_term_has_one_owner_when_scheduling_unequal_costs(costs):
    n = jax.device_count()
    slots = np.asarray(scheduled_operator_term_indices(tuple(costs), n)).reshape(n, -1)
    assert slots.shape[1] == (len(costs) + n - 1) // n
    np.testing.assert_array_equal(
        np.sort(slots[slots != len(costs)]), np.arange(len(costs))
    )
    loads = np.r_[costs, 0][slots].sum(1)
    assert loads.max() - loads.min() <= max(costs)
    # A missing/doubled term changes the weighted observable even with equal costs.
    values = np.arange(1, len(costs) + 1) ** 2
    assert np.r_[values, 0][slots].sum() == values.sum()


@pytest.mark.parametrize("terms", [1, 2, 3, 7, 9])
@pytest.mark.parametrize("samples", [4, 7, 16])
def test_plan_tiles_all_devices_and_only_splits_a_divisible_sample_batch(
    terms, samples
):
    with execution(
        operators=True, mesh_sample_axis_name="walkers", mesh_operator_axis_name="terms"
    ):
        costs = tuple(range(1, terms + 1))
        plan = plan_operator_dispatch(costs, sample_count=samples, enabled=None)
        assert plan.operator_axis == "terms"
        if plan.uses_sample_axis:
            assert plan.sample_axis == "walkers"
        assert plan.mesh.size == jax.device_count()
        assert samples % plan.sample_partitions == 0
        assert plan.sample_partitions * plan.operator_partitions == jax.device_count()
        assert (
            plan_operator_dispatch(costs, sample_count=samples, enabled=False) is None
        )
        np.testing.assert_array_equal(
            np.sort(
                np.asarray(plan.term_indices)[np.asarray(plan.term_indices) < terms]
            ),
            np.arange(terms),
        )


@pytest.mark.parametrize("terms", [1, 2, 3, 4, 7])
def test_padding_operator_terms_never_creates_a_matrix_element(terms):
    with execution(operators=True):
        x = np.arange(terms * 3 * 2, dtype=np.int32).reshape(terms, 3, 2)
        w = np.arange(terms * 3).reshape(terms, 3) - 1j
        targets, mels = place_operator_terms(
            jnp.asarray(x), jnp.asarray(w), enabled=True
        )
        n = jax.device_count()
        padding = (-terms) % n
        check_slices(
            targets,
            np.pad(x, ((0, padding), (0, 0), (0, 0)), mode="edge"),
            partitions=n,
        )
        check_slices(mels, np.pad(w, ((0, padding), (0, 0))), partitions=n)
