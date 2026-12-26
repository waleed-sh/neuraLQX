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


"""Run independent ranks with local, cross-rank and fully three-dimensional mesh layouts."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize(
    "devices",
    [1, 2, 3, 4],
    ids=["tensor-across-ranks", "sample-and-tensor", "cross-rank-group", "three-axes"],
)
def test_real_ranks_agree_on_network_energies_gradients_and_projector_support(
    tmp_path, devices
):
    run_cpu_cluster(
        "tests.sharding.nn._distributed_worker",
        tmp_path,
        local_devices=devices,
        timeout=200,
    )
