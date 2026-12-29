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


"""Exercise the cluster launcher with real, lightweight Python ranks."""

import os
import sys
import time
from pathlib import Path

import pytest

from tests.sharding.cluster import run_cpu_cluster


def _probe():
    _, address, rank, count, workload = sys.argv
    assert address.startswith("127.0.0.1:") and count == "2"
    root = Path(os.environ["NEURALQX_TEST_CLUSTER_DIR"])
    with (root / f"starts-{rank}").open("a") as stream:
        stream.write(f"{workload}\n")
    if workload == "error" and rank == "0":
        raise AssertionError("injected rank error")
    # The parent must reap this process even when its peer fails first.
    time.sleep(60)


@pytest.mark.distributed
def test_timeout_keeps_both_stacks_and_fails_on_the_first_attempt(tmp_path, monkeypatch):
    logs = tmp_path / "logs"
    monkeypatch.setenv("NEURALQX_TEST_RANK_LOG_DIR", str(logs))
    with pytest.raises(AssertionError, match="timeout after 8s") as error:
        run_cpu_cluster(__name__, tmp_path, timeout=8, worker_args=("stall",))

    assert "statuses before cleanup [None, None]" in str(error.value)
    for rank in (0, 1):
        assert (tmp_path / f"starts-{rank}").read_text() == "stall\n"
        log = (logs / tmp_path.name / f"rank-{rank}.log").read_text()
        assert f"rank {rank} | {__name__}" in log
        assert "in _probe" in log
        assert log in str(error.value)


@pytest.mark.distributed
def test_rank_error_is_reported_as_a_failure_without_a_retry(tmp_path, monkeypatch):
    monkeypatch.delenv("NEURALQX_TEST_RANK_LOG_DIR", raising=False)
    with pytest.raises(AssertionError, match="rank failure") as error:
        run_cpu_cluster(__name__, tmp_path, timeout=30, worker_args=("error",))

    assert "AssertionError: injected rank error" in str(error.value)
    assert (tmp_path / "starts-0").read_text() == "error\n"


if __name__ == "__main__":
    _probe()
