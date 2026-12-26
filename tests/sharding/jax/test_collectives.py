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


"""Run the same transpose and placement reference on reordered and tensor meshes."""

import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.sharding.layouts import execution

from .collectives import check_collective
from .collectives import check_connected_placement

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def test_owned_connections_and_transpose_on_reversed_devices():
    check_connected_placement()


def test_replicated_coefficients_receive_one_gradient_from_each_sample_worker():
    n = jax.device_count()
    if n < 4 or n % 2:
        pytest.skip("requires independent sample and tensor axes")
    with execution(tensor=2, mesh_sample_axis_size=n // 2):
        mesh = tensor_mesh()
        check_collective(mesh, mesh.axis_names[0])
