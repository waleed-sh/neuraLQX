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


"""Rank timelines with analytically known drift, offsets, uncertainty and flow ownership."""

import json
import sys

import pytest

from neuralqx.profile import ProfileError
from neuralqx.profile import merge_traces
from neuralqx.profile.__main__ import main
from neuralqx.profile.distributed.clock import ClockMap
from neuralqx.profile.distributed.clock import ClockSample
from neuralqx.profile.trace.io import write_trace
from tests.profile.test_recording import read_trace


def rank_file(root, rank, n=2, method="tcp_round_trip"):
    folder = root / str(rank)
    folder.mkdir(exist_ok=True)
    origin = 2**58 + rank * 400_000
    offset = rank * 8_000
    sample = {"local_ns": origin, "offset_ns": offset, "uncertainty_ns": 2}
    end = dict(sample, local_ns=origin + 1_000_000, offset_ns=offset + rank * 2000)
    entry = {
        "schema": "neuralqx.profile.rank.v1",
        "hostname": f"host-{rank}",
        "run_id": "run",
        "index": rank,
        "count": n,
        "origin_ns": origin,
        "clock": {"method": method, "start": sample, "end": end},
        "status": "ok",
    }
    path = folder / "manifest.json"
    path.write_text(json.dumps(entry))
    rows = [
        {
            "ph": "M",
            "name": "process_name",
            "pid": 4,
            "tid": 7,
            "args": {"name": "device"},
        },
        {"ph": "M", "name": "process_sort_index", "pid": 4, "args": {}},
        {"ph": "X", "name": f"work-{rank}", "pid": 4, "tid": 7, "ts": 12.5, "dur": 20},
    ]
    rows.extend(
        {
            "ph": phase,
            "name": f"flow-{rank}",
            "cat": "work",
            "pid": pid,
            "tid": 7,
            "id": 5,
            "bind_id": 5,
            "id2": {"local": 2, "global": 2},
            "ts": 13,
        }
        for phase, pid in [("s", 4), ("f", 8)]
    )
    write_trace(folder / "trace.json.gz", rows, {})
    return path


def test_rank_merge_preserves_absolute_time_and_competing_id_namespaces(tmp_path):
    paths = [rank_file(tmp_path, r) for r in range(2)]
    trace = read_trace(merge_traces(paths[::-1], tmp_path / "full.json.gz"))
    meta = trace["neuralqx"]
    assert meta["complete"] and meta["missing_ranks"] == [] and not meta["data_loss"]
    assert meta["clock_origin_ns"] == 2**58 and meta["clock_uncertainty_ns"] == {
        "0": 2,
        "1": 2,
    }
    rows = trace["traceEvents"]
    runs = [r for r in rows if r["ph"] == "X"]
    assert [r["ts"] for r in runs] == pytest.approx([12.5, 420.525])
    assert [r["dur"] for r in runs] == pytest.approx([20, 20.04])
    assert len({r["pid"] for r in runs}) == len({r["tid"] for r in runs}) == 2
    keys = []
    for rank in [0, 1]:
        a, b = [r for r in rows if r["name"] == f"flow-{rank}"]
        assert a["id"] == a["bind_id"] == b["id"]
        assert (
            a["id2"]["local"] != b["id2"]["local"]
            and a["id2"]["global"] == b["id2"]["global"]
        )
        keys.append(a["id"])
    assert keys[0] != keys[1]


def test_offline_partial_merge_requires_explicit_offsets_and_exposes_uncertainty(
    tmp_path, monkeypatch, capsys
):
    path = rank_file(tmp_path, 1, method="unmapped")
    out = tmp_path / "m.json.gz"
    with pytest.raises(ProfileError, match="Missing"):
        merge_traces([path], out)
    with pytest.raises(ProfileError, match="clock"):
        merge_traces([path], out, allow_partial=True)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "profile",
            "merge",
            str(path),
            "--output",
            str(out),
            "--allow-partial",
            "--clock-offset",
            "1=-110",
        ],
    )
    main()
    assert str(out) in capsys.readouterr().out
    m = read_trace(out)["neuralqx"]
    assert (
        m["missing_ranks"] == [0]
        and m["clock_uncertainty_ns"] == {"1": None}
        and not m["complete"]
    )
    saved = out.read_bytes()
    monkeypatch.setattr(sys, "argv", [*sys.argv, "--clock-offset", "1=10"])
    with pytest.raises(SystemExit):
        main()
    assert out.read_bytes() == saved


@pytest.mark.parametrize(
    "change",
    [
        {"schema": "obsolete"},
        {"clock": None},
        {"index": True},
        {"hostname": None},
        {"count": 0},
        {"clock": {"method": "other"}},
        {"index": -1},
        {"run_id": 91},
    ],
)
def test_bad_rank_metadata_cannot_replace_the_last_successful_merge(tmp_path, change):
    path = rank_file(tmp_path, 0, 1)
    out = merge_traces([path], tmp_path / "m.json.gz")
    previous = out.read_bytes()
    path.write_text(json.dumps(dict(json.loads(path.read_text()), **change)))
    with pytest.raises(ProfileError):
        merge_traces([path], out)
    assert out.read_bytes() == previous


@pytest.mark.parametrize("times", [(5, 10, 9, 15), (10, 5, 6, 9), (0, 0, 10, 3)])
def test_clock_rejects_impossible_round_trips(times):
    with pytest.raises(ProfileError):
        ClockSample.round_trip(*times)


def test_delay_uncertainty_and_unresolved_drift():
    measured = ClockSample.round_trip(1000, 1207, 1212, 1019)
    assert (measured.local_ns, measured.offset_ns, measured.uncertainty_ns) == (
        1009,
        200,
        7,
    )
    a = measured.to_dict()
    b = dict(a, local_ns=1001009, offset_ns=204)
    mapping = ClockMap(a, b)
    assert (
        mapping.slope == 0
        and mapping.uncertainty_ns == 11
        and mapping.root_ns(900) == 1100
    )
    for end in (dict(b, local_ns=1000), dict(b, offset_ns=50000)):
        with pytest.raises(ProfileError):
            ClockMap(a, end)
