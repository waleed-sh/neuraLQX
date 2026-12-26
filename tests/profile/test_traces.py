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


"""Check streamed artifacts and native-to-host clock conversion against analytic timelines."""

import gzip
import json

import jax.numpy as jnp
import pytest

import jax
from neuralqx import profile as p
from neuralqx.profile._instrumentation import region
from neuralqx.profile.backends.jax import JaxCollector
from neuralqx.profile.trace.io import iter_events
from neuralqx.profile.trace.io import write_trace

from .test_recording import read_trace


@pytest.mark.parametrize("suffix", [".json", ".json.gz"])
def test_chunk_boundaries_unicode_and_atomic_replacement(tmp_path, suffix):
    path = tmp_path / ("trace" + suffix)
    rows = [
        {"name": "Ω" * 28001, "args": {"message": "line\n\tcurve 🌀"}, "ts": n}
        for n in range(4)
    ]
    write_trace(path, iter(rows), {"title": "matrix"})
    assert list(iter_events(path)) == rows
    original = path.read_bytes()

    def interrupted():
        yield from rows
        raise OSError("collector stopped")

    with pytest.raises(OSError, match="stopped"):
        write_trace(path, interrupted(), {})
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    payload = json.dumps({"before": [2], "traceEvents": [{}, *rows], "after": 13})
    opener = gzip.open if suffix.endswith("gz") else open
    with opener(path, "wt", encoding="utf-8") as file:
        file.write(payload)
    assert list(iter_events(path)) == rows


@pytest.mark.parametrize(
    "payload",
    [
        "{}",
        '{"traceEvents":[1]}',
        '{"traceEvents":[],"traceEvents":[]}',
        '{"traceEvents":[{},]}',
        '{"traceEvents":[],}',
        '{"traceEvents":[]} 2',
        "{2:[]}",
        '{"other":',
        '{"traceEvents":{}}',
    ],
)
def test_unreadable_traces_do_not_silently_report_success(tmp_path, payload):
    path = tmp_path / "trace.json"
    path.write_text(payload)
    with pytest.raises(p.ProfileError):
        list(iter_events(path))


def test_native_clock_offsets_clip_windows_and_scope_flow_ids(tmp_path):
    path = tmp_path / "native.json.gz"
    native = JaxCollector(tmp_path, p.ProfileOptions())
    native.path = path
    native.anchors = {
        "broad": {"local_ns": 40_000, "uncertainty_ns": 115},
        "narrow": {"local_ns": 20_000, "uncertainty_ns": 2},
    }
    rows = [
        {"name": "broad", "ts": 70},
        {"name": "narrow", "ts": 50},
        {"ph": "M", "name": "process_name"},
        {"ph": "i", "name": "unstamped"},
    ]
    for name, t, d in (
        ("left", 43, 9),
        ("right", 57, 8),
        ("both", 42, 30),
        ("inside", 53, 3),
        ("before", 40, 6),
        ("after", 65, 2),
    ):
        rows.append({"name": name, "ph": "X", "ts": t, "dur": d})
    rows.extend(
        {"ph": "s", "ts": t, "name": str(t), "id": 7, "bind_id": 7, "id2": {"local": 3}}
        for t in (49, 51, 61)
    )
    write_trace(path, rows, {})
    result = {r["name"]: r for r in native.events(10_000, 20_000, 30_000, 3)}
    assert set(result) == {"process_name", "left", "right", "both", "inside", "51"}
    assert [
        (result[n]["ts"], result[n]["dur"]) for n in ("left", "right", "both", "inside")
    ] == [
        (10, 2),
        (17, 3),
        (10, 10),
        (13, 3),
    ]
    assert all(
        result[n]["args"]["neuralqx_clipped_at_boundary"]
        for n in ("left", "right", "both")
    )
    assert (result["51"]["id"], result["51"]["bind_id"], result["51"]["id2"]) == (
        "w3:7",
        "w3:7",
        {"local": "w3:3"},
    )
    assert native.calibrate()["uncertainty_ns"] == 2
    missing = JaxCollector(tmp_path, p.ProfileOptions())
    with pytest.raises(p.ProfileError):
        missing.calibrate()
    missing.path = path
    with pytest.raises(p.ProfileError):
        missing.calibrate()


@pytest.mark.jaxjit
def test_real_native_capture_aligns_compiled_work_and_scheduled_steps(tmp_path):
    x = jnp.linspace(-1.0, 1.0, 16)

    @jax.jit
    def compute(x):
        with p.compiled_scope("physical_kernel"):
            return jnp.vdot(x, x)

    expected = compute(x).block_until_ready()
    with p.Profiler(
        tmp_path,
        options=p.ProfileOptions(level="trace"),
        schedule=p.Schedule(warmup=1, active=1, repeat=2),
    ) as cap:
        for i in range(4):
            with region(f"iteration-{i}", step_num=i):
                y = compute(x)
            cap.step(wait_for=y)
    assert jnp.allclose(y, expected)
    trace = read_trace(cap.result.rank_trace)["traceEvents"]
    windows = json.loads(cap.result.manifest_path.read_text())["windows"]
    assert len(windows) == 2
    spans = {r["name"]: r for r in trace if r.get("cat") == "neuralqx"}
    assert set(spans) == {"iteration-1", "iteration-3"}
    for win, i in zip(windows, [1, 3], strict=True):
        assert win["native_events"] > 0 and win["completion_waited"]
        assert (cap.result.manifest_path.parent / win["native_trace"]).is_file()
        assert {d["platform"] for d in win["devices"]} == {jax.default_backend()}
        matching = [
            r
            for r in trace
            if r.get("name") == f"iteration-{i}"
            and r.get("cat") != "neuralqx"
            and r["ph"] == "X"
        ]
        assert matching
        host = spans[f"iteration-{i}"]
        assert any(
            r["ts"] <= host["ts"] + host["dur"] and host["ts"] <= r["ts"] + r["dur"]
            for r in matching
        )


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "level,python_tracer,records_python",
    [("full", None, True), ("full", 0, False), ("trace", 1, True)],
)
def test_native_python_trace_respects_capture_level_and_explicit_override(
    tmp_path, level, python_tracer, records_python
):
    def unannotated_python_probe(x):
        return x * x + 1

    options = p.ProfileOptions(level=level, jax_python_tracer_level=python_tracer)
    with p.Profiler(tmp_path, options=options) as session:
        assert unannotated_python_probe(7) == 50
    records = iter_events(session.result.rank_trace)
    assert (
        any("unannotated_python_probe" in event.get("name", "") for event in records)
        is records_python
    )
