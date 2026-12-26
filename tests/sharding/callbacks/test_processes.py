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


"""Test root-only reporting and collective stop decisions on independent ranks."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize("devices", [1, 2], ids=["sharded-samples", "sharded-network"])
def test_only_root_publishes_and_every_rank_stops_with_the_same_expectation(
    tmp_path, devices
):
    run_cpu_cluster(
        "tests.sharding.callbacks._distributed_worker",
        tmp_path,
        local_devices=devices,
        timeout=125,
    )
