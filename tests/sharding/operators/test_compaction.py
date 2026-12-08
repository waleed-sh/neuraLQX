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


"""Variable connectivity per device and identical data for tensor replicas."""

import pytest

from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .compact import check_compact

pytestmark = pytest.mark.multidevice


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("empty", [False, True])
def test_compact_owners_reconstruct_all_unpadded_rows(tensor, empty):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_compact(empty)
