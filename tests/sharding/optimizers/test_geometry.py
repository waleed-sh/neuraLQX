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


"""Global QGT reductions and solves on deliberately unequal sample partitions."""

import pytest

from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from tests.sharding.layouts import execution

from .geometry import geometry_case

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "holomorphic", "complex"])
@pytest.mark.parametrize("weights", ["uniform", "unequal", "empty-partition"])
@pytest.mark.parametrize("chunk,method", [(None, "cg"), (2, "direct"), (3, "gmres")])
def test_metric_matvec_and_natural_gradient_use_the_global_measure(
    build, mode, weights, chunk, method
):
    with execution():
        geometry_case(build, mode, weights, chunk, method)
