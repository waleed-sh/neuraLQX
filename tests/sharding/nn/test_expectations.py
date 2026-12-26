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


"""Exact energies and parameter derivatives for the public variational-state API."""

import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.nn.reference import MODELS
from tests.sharding.layouts import execution

from .estimator_actions import check_tensor_estimator
from .expectations import MODE_IDS
from .expectations import MODES
from .expectations import check_energy

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize(
    "squared", [False, True], ids=["linear", "independent-squares"]
)
@pytest.mark.parametrize("stream,power", [(False, 2.0), (True, 1.5)])
def test_all_three_axes_share_network_collectives_across_unequal_term_groups(
    squared, stream, power
):
    if jax.device_count() < 4 or jax.device_count() % 4:
        pytest.skip("requires independent tensor and operator workers")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=jax.device_count() // 4,
        mesh_operator_axis_size=2,
    ):
        check_tensor_estimator(squared, stream, power)


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_all_sharding_switches_preserve_the_born_energy_and_gradient(kind, mode):
    check_energy(kind, mode, streaming=mode[1])


@pytest.mark.parametrize("projection", ["nonvacuum", "even"])
@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize(
    "mode",
    [(True, False, False), (False, False, True), (True, True, True)],
    ids=["samples", "tensor", "joint"],
)
def test_projected_models_have_the_dense_projected_expectation(kind, mode, projection):
    check_energy(kind, mode, projection, streaming=mode[1])


@pytest.mark.parametrize("projection", ["plain", "nonvacuum", "even"])
def test_all_three_axes_preserve_the_squared_residual_and_its_gradient(projection):
    if jax.device_count() < 8 or jax.device_count() % 4:
        pytest.skip("requires two nontrivial work axes and a tensor group")
    check_energy("mlp", (True, True, True), projection, streaming=True, square=True)


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("projection", ["plain", "phase", "selected"])
def test_all_three_axes_keep_global_energies_and_projector_interference(
    kind, projection
):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor partitions")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        assert tuple(tensor_mesh().devices.shape) == (n // 4, 2, 2)
        check_energy(kind, (True, True, True), projection, streaming=True)
