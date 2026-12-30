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


"""Exercise multi-VMC across an actual process boundary and crossing tensor groups."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
def test_optimizer_histories_on_separate_axes(tmp_path):
    run_cpu_cluster("tests.sharding.driver._distributed_worker", tmp_path, timeout=150)


@pytest.mark.distributed
@pytest.mark.parametrize("devices", [3, 4], ids=("cross-rank-tensor", "all-three-axes"))
@pytest.mark.parametrize("workload", ["joint", "live", "heterogeneous"])
def test_optimizer_histories_and_pair_gradients_on_both_ranks(tmp_path, devices, workload):
    # Independent drivers get fresh CPU collectives. Both steps of the joint
    # update stay in the same process so the second tests optimizer history.
    run_cpu_cluster(
        "tests.sharding.driver._distributed_worker",
        tmp_path,
        local_devices=devices,
        timeout=150,
        worker_args=(workload,),
    )
