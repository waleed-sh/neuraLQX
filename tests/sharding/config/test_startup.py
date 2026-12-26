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


"""Start JAX from neuraLQX environment settings before backend discovery."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
def test_config_initializes_the_requested_ranks_and_coordinates_global_data(tmp_path):
    run_cpu_cluster(
        "tests.sharding.config._distributed_worker", tmp_path, local_devices=2
    )
