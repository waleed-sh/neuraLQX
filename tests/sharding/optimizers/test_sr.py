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


"""A complete natural-gradient update with partitioned samples and trainable weights."""

import pytest

from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .natural_gradient import check_energy_step
from .sampled_step import check_sampled_steps

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("method", [solver.cholesky, solver.cg])
@pytest.mark.parametrize("tensor", [1, 2])
def test_global_force_and_sr_lower_the_exact_hamiltonian_energy(build, method, tensor):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_energy_step(build, method, tensor)


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.installed_wheel
def test_two_sampled_sr_updates_track_the_global_histogram(tensor):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_sampled_steps(tensor)
