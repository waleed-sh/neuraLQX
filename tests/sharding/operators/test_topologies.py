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


"""Distinct sample, operator, and tensor axes in one variational calculation."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.sampler import MetropolisLocal
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.vqs import VariationalState
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution

from .expectations import distributed_expectation

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def table_log(params, x):
    return params["table"][x[..., 0].astype(jnp.int32)].sum(axis=-1)


@pytest.mark.parametrize(
    "case,match",
    [
        ("aliased", "distinct"),
        ("disabled", "Disabled"),
        ("too-large", "divide"),
        ("unused", "use all"),
    ],
)
def test_invalid_work_axes_are_rejected_and_a_valid_mesh_still_works(case, match):
    n = jax.device_count()
    options = {
        "aliased": {"mesh_operator_axis_name": "same", "mesh_tensor_axis_name": "same"},
        "disabled": {"samples": False, "mesh_sample_axis_size": 2},
        "too-large": {"mesh_tensor_axis_size": n + 1},
        "unused": {
            "mesh_sample_axis_size": 1,
            "mesh_operator_axis_size": 1,
            "mesh_tensor_axis_size": 1,
        },
    }[case]
    h = levels(2)
    with (
        pytest.raises(NeuralqxValueError, match=match),
        execution(operators=True, tensor=2, **options),
    ):
        tensor_mesh()
    with execution():
        sampler = MetropolisLocal(h, n_chains_per_device=5)
        assert sampler.n_chains == 5 * n


def test_tensor_only_group_counts_the_replicated_chains_once():
    n = jax.device_count()
    with execution(samples=False, tensor=n):
        h = levels(2)
        sampler = MetropolisLocal(h, n_chains=5)
        table = np.repeat(np.array([[0.08], [-0.19]]) / n, n, axis=1)
        state = VariationalState(
            sampler=sampler,
            apply_fn=table_log,
            parameters={"table": jnp.asarray(table)},
            n_samples=45,
            seed=82,
        )
        x, end = state.sample()
        assert sampler.sample_device_count == 1 and end.rng.shape == ()
        check_slices(state.parameters["table"], table, partitions=n, atol=2e-7)
        check_slices(x, np.asarray(x), partitions=1)
        assert x.shape == (5, 9, 1) and int(end.n_steps) == 45
        op = MatrixRows(h, jnp.asarray(np.diag([-2.0, 1.0])), hermitian=True)
        p = np.asarray(x).mean()
        stats, force = state.expect_and_grad(op)
        np.testing.assert_allclose(stats.mean, 3 * p - 2, atol=5e-6)
        gradient = np.tile(6 * p * (1 - p) * np.array([[-1.0], [1.0]]), (1, n))
        np.testing.assert_allclose(force["table"], gradient, atol=6e-6)


@pytest.mark.parametrize("kind", ["linear", "independent-squares", "coherent-square"])
@pytest.mark.parametrize("streaming", [False, True])
def test_all_three_axes_are_nontrivial_and_recover_one_born_expectation(
    kind, streaming
):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires at least two partitions on each of three axes")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        mesh = tensor_mesh()
        assert tuple(mesh.devices.shape) == (n // 4, 2, 2)
        plan = plan_operator_dispatch((1, 2, 3), sample_count=8 * n, enabled=True)
        assert plan.sample_partitions == n // 4 and plan.operator_partitions == 2
        samples, _ = distributed_expectation(kind, streaming)
        check_slices(samples, np.asarray(samples), partitions=n // 2)
