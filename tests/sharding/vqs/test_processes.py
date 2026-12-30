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


"""Run VQS reductions with genuinely different data and tensor slices on each rank."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize("local_devices", [1, 2], ids=["two-ranks", "paired-axes"])
def test_rank_owned_wavefunction_and_global_density_ratios(tmp_path, local_devices):
    run_cpu_cluster(
        "tests.sharding.vqs._distributed_worker",
        tmp_path,
        local_devices=local_devices,
        timeout=220,
    )


@pytest.mark.distributed
@pytest.mark.parametrize("local_devices", [3, 4], ids=["cross-rank-tensor", "three-axes"])
@pytest.mark.parametrize("workload", ["adaptation", "born", "importance"])
def test_process_boundary_estimators(tmp_path, local_devices, workload):
    run_cpu_cluster(
        "tests.sharding.vqs._distributed_worker",
        tmp_path,
        local_devices=local_devices,
        timeout=220,
        worker_args=(workload,),
    )
