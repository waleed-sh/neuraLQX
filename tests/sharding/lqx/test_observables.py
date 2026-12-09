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


"""Reference constraints and their gradients across all combinations of work axes."""

import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.sharding.layouts import execution
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES

from .observables import check_observable

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", ["wcl", "su2", "qr"])
@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_physical_model_expectation_and_energy_gradient(kind, mode):
    check_observable(kind, mode, projected=mode[2])


@pytest.mark.parametrize("kind", ["wcl", "su2", "qr"])
def test_all_three_axes_preserve_projected_constraint_expectations(kind):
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
        check_observable(kind, (True, True, True), True)
