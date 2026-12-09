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


"""Offline data integrity and failure recovery before all rank artifacts are available."""

import json

import pytest

from neuralqx import profile as p
from neuralqx.profile.trace.io import write_trace
from tests.sharding.profile.test_merge import rank_file


@pytest.mark.parametrize(
    "problem",
    [
        "invalid_json",
        "missing",
        "clock_field",
        "uncertainty",
        "other_run",
        "index",
        "empty",
        "duplicate",
        "alias",
        "offset",
        "ts",
        "duration",
    ],
)
def test_merge_refuses_ambiguous_clocks_or_incomplete_timing_without_overwriting(
    tmp_path, problem
):
    paths = [rank_file(tmp_path, r) for r in range(2)]
    out = tmp_path / "merged.json.gz"
    out.write_bytes(b"previous")
    opts = {}
    m = json.loads(paths[1].read_text())
    if problem == "invalid_json":
        paths[1].write_text("{")
    elif problem == "missing":
        paths[1].write_text("{}")
    elif problem == "empty":
        paths = []
    elif problem == "duplicate":
        paths[0] = paths[1]
    elif problem == "alias":
        out = paths[0].with_name("trace.json.gz")
    elif problem == "offset":
        opts["clock_offsets_ns"] = {0: 1.5}
    elif problem in ("ts", "duration"):
        row = {
            "name": "dispatch",
            "ph": "X",
            "dur": -1 if problem == "duration" else 1,
            "ts": "invalid" if problem == "ts" else 0,
        }
        write_trace(paths[1].with_name("trace.json.gz"), [row], {})
    else:
        if problem == "clock_field":
            del m["clock"]["end"]["local_ns"]
        if problem == "uncertainty":
            m["clock"]["end"]["uncertainty_ns"] = -1
        if problem == "index":
            m["index"] = 2
        if problem == "other_run":
            m["run_id"] = "previous-session"
        paths[1].write_text(json.dumps(m))
    before = out.read_bytes()
    with pytest.raises(p.ProfileError):
        p.merge_traces(paths, out, **opts)
    assert out.read_bytes() == before


@pytest.mark.parametrize(
    "opts,reason",
    [
        ({}, "run_id"),
        (
            {"run_id": "session", "transport": "offline", "telemetry": "auto"},
            "telemetry_scope",
        ),
    ],
)
def test_offline_rank_registration_errors_release_session_owner(tmp_path, opts, reason):
    with pytest.raises(ValueError, match=reason):
        with p.Profiler(
            tmp_path, options=p.ProfileOptions(**opts), rank=0, world_size=2
        ):
            pass
    with p.Profiler(tmp_path) as recovery:
        p.event("recovered")
    assert recovery.result.trace_path.is_file()
