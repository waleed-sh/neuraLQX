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


"""Trace collection from two independent JAX processes on shared and private filesystems."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
@pytest.mark.parametrize("transport", ["shared", "tcp", "offline"])
@pytest.mark.parametrize(
    "local_devices", [3, 4], ids=["cross-rank-tensor", "three-axes"]
)
def test_profile_transport_and_collective_execution(
    tmp_path, monkeypatch, local_devices, transport
):
    # Give each transport fresh JAX processes, its own logs and a bounded deadline.
    monkeypatch.setenv("NEURALQX_TEST_PROFILE_TRANSPORT", transport)
    run_cpu_cluster(
        "tests.sharding.profile._worker",
        tmp_path,
        local_devices=local_devices,
        timeout=150,
    )


@pytest.mark.distributed
def test_rank_events_and_physical_gradients_survive_every_sharding_policy(tmp_path):
    run_cpu_cluster(
        "tests.sharding.profile._worker", tmp_path, local_devices=2, timeout=180
    )
