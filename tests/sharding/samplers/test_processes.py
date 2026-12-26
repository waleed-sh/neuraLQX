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


"""Exercise global inputs and tensor partitions across two independent JAX processes."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize(
    "local_devices",
    [1, 2, 3, 4],
    ids=[
        "one-device-per-rank",
        "two-devices-per-rank",
        "cross-rank-tensors",
        "three-work-axes",
    ],
)
def test_two_processes_agree_with_the_global_scientific_reference(
    tmp_path, local_devices
):
    run_cpu_cluster(
        "tests.sharding.samplers._distributed_worker",
        tmp_path,
        local_devices=local_devices,
        timeout=150,
    )


@pytest.mark.distributed
@pytest.mark.parametrize(
    "local_devices", [1, 2], ids=["sample-mesh", "sample-tensor-mesh"]
)
def test_failed_support_on_one_rank_is_reported_by_all_ranks(tmp_path, local_devices):
    run_cpu_cluster(
        "tests.sharding.samplers._support_worker",
        tmp_path,
        local_devices=local_devices,
        timeout=80,
    )
