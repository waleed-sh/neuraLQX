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


"""Sharded operator blur and importance measures, including tensor-partitioned parameters."""

import pytest

from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .importance import check_blur

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", ["padded", "compact", "degree"])
@pytest.mark.parametrize("tensor", [1, 2])
def test_forward_frequency_reverse_density_and_global_score(kind, tensor):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_blur(kind, tensor)
