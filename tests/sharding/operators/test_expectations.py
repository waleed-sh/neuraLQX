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


"""Expectation and gradient reductions over operator, chain, and tensor axes."""

import pytest

from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .expectations import distributed_expectation

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize(
    "kind",
    ["linear", "coherent-square", "independent-squares", "destructive", "product"],
)
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("layout", ["samples", "operators", "joint", "tensor"])
def test_operator_expectation_and_gradient_against_dense_born_quotient(
    kind, streaming, layout
):
    if layout == "tensor":
        needs_tensor_group()
    with execution(
        samples=layout != "operators",
        operators=layout != "samples",
        tensor=2 if layout == "tensor" else 1,
    ):
        distributed_expectation(kind, streaming)
