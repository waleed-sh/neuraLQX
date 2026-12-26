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


"""Distributed reductions and portable snapshots with actual rank-owned shards."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize(
    "local_devices", [3, 4], ids=["cross-rank-tensor", "three-axes"]
)
def test_rank_owned_statistics_and_checkpoint_agreement(tmp_path, local_devices):
    run_cpu_cluster(
        "tests.sharding.utils._worker",
        tmp_path,
        local_devices=local_devices,
        timeout=150,
    )


@pytest.mark.distributed
def test_statistics_and_sampler_continuation_across_all_rank_layouts(tmp_path):
    run_cpu_cluster(
        "tests.sharding.utils._worker", tmp_path, local_devices=2, timeout=180
    )
