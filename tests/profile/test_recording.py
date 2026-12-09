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


"""Validate public recording lifetimes and independent task lanes from committed traces."""

import asyncio
import gzip
import json
from concurrent.futures import ThreadPoolExecutor

import jax.numpy as jnp
import pytest
from hypothesis import given
from hypothesis import strategies as st

from neuralqx import profile as p
from neuralqx.profile.errors import ProfileError
from neuralqx.profile.errors import ProfileStateError


def read_trace(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


@given(
    wait=st.integers(0, 4),
    warmup=st.integers(0, 4),
    active=st.integers(1, 6),
    repeat=st.integers(0, 5),
    skip=st.integers(0, 4),
)
def test_finite_and_repeating_schedules_match_explicit_phase_sequences(
    wait, warmup, active, repeat, skip
):
    schedule = p.Schedule(
        wait=wait, warmup=warmup, active=active, repeat=repeat, skip_first=skip
    )
    phases = ["wait"] * wait + ["warmup"] * warmup + ["record"] * active
    expected = ["wait"] * skip + phases * (repeat or 6)
    if repeat:
        expected += ["wait"] * len(phases)
    assert [schedule.action(i).value for i in range(len(expected))] == expected
    cycles = [-1] * skip + [
        cycle for cycle in range(repeat + 1 if repeat else 6) for _ in phases
    ]
    assert [schedule.cycle(i) for i in range(len(expected))] == cycles


@pytest.mark.parametrize("repeat", [0, 1, 2])
@pytest.mark.parametrize("warmup,wait", [(0, 0), (1, 2)])
def test_schedule_windows_retain_exact_iterations_and_boundaries(
    tmp_path, repeat, warmup, wait
):
    schedule = p.Schedule(
        skip_first=1, warmup=warmup, wait=wait, active=2, repeat=repeat
    )
    expected = ["wait"] + (["wait"] * wait + ["warmup"] * warmup + ["record"] * 2) * (
        repeat or 12
    )
    expected = (expected + ["wait"] * 20)[:12]
    with p.Profiler(tmp_path, level="basic", schedule=schedule) as capture:
        for i, action in enumerate(expected):
            assert schedule.action(i).value == action
            p.event("iteration", attributes={"i": i})
            with p.span("work"):
                p.counter("mass", {"count": i})
            capture.step(wait_for=jnp.asarray(i))
    manifest = json.loads(capture.result.manifest_path.read_text())
    events = read_trace(capture.result.rank_trace)["traceEvents"]
    indices = [i for i, step in enumerate(expected) if step == "record"]
    assert [e["args"]["i"] for e in events if e["name"] == "iteration"] == indices
    assert [e["args"]["step"] for e in events if e["name"] == "step"] == indices
    assert [e["args"]["count"] for e in events if e["name"] == "mass"] == indices
    assert all(e["dur"] >= 0 for e in events if e["ph"] == "X")
    assert manifest["status"] == "ok" and not manifest["recording"]["dropped_events"]
    assert read_trace(capture.result.trace_path)["neuralqx"]["complete"]
    assert capture.stop() is capture.result


@pytest.mark.parametrize(
    "bad", [{"active": 0}, {"wait": -1}, {"repeat": True}, {"skip_first": 0.5}]
)
def test_schedule_rejects_invalid_counts_and_step_indices(bad):
    with pytest.raises(ValueError):
        p.Schedule(**bad)
    with pytest.raises(ValueError):
        p.Schedule().cycle(-1)


def test_recording_owner_error_and_recovery_preserve_original_workload(tmp_path):
    session = p.Profiler(tmp_path, run_id="first", level="basic")
    with pytest.raises(LookupError, match="workload"):
        with session:
            with pytest.raises(ProfileStateError):
                p.Profiler(tmp_path, run_id="nested", level="basic").start()
            with ThreadPoolExecutor(1) as pool, pytest.raises(ProfileStateError):
                pool.submit(session.step).result()
            with p.span("outer"):
                with p.span("inner"):
                    raise LookupError("workload")
    events = read_trace(session.result.trace_path)["traceEvents"]
    spans = {e["name"]: e for e in events if e["name"] in ("outer", "inner")}
    assert set(spans) == {"outer", "inner"}
    assert all(e["args"]["exception_type"] == "LookupError" for e in spans.values())
    assert (
        spans["outer"]["ts"] <= spans["inner"]["ts"]
        and spans["outer"]["dur"] >= spans["inner"]["dur"]
    )
    manifest = json.loads(session.result.manifest_path.read_text())
    assert (manifest["status"], manifest["workload_exception"]) == (
        "error",
        "LookupError",
    )
    with pytest.raises(ProfileStateError):
        session.step()
    with pytest.raises(ProfileStateError):
        session.start()
    with pytest.raises(FileExistsError):
        p.Profiler(tmp_path, level="basic", run_id="first").start()
    with p.Profiler(tmp_path, level="basic", run_id="recovered"):
        p.event("recovered")


def test_off_mode_and_lazy_attributes_have_no_observable_side_effects(tmp_path):
    class Sentinel:
        def __array__(self, *args):
            pytest.fail("disabled annotations tried to read a device")

    with p.Profiler(tmp_path, level="off") as cap:
        with p.span("", attributes={"a": Sentinel()}):
            p.counter("", {"a": Sentinel()})
            p.event("", attributes={"a": Sentinel()})
        cap.step(wait_for=Sentinel())
    assert cap.result.run_dir is None and not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "metadata",
    [
        {"": 1},
        {"a": jnp.ones(2)},
        {"x": float("inf")},
        {"x": 2**68},
        {"x": "s" * 1025},
        {str(i): i for i in range(33)},
        {str(i): "x" * 900 for i in range(5)},
    ],
)
def test_invalid_metadata_is_never_an_event(tmp_path, metadata):
    with p.Profiler(tmp_path, level="basic") as session:
        with pytest.raises((TypeError, ValueError)):
            p.event("invalid", attributes=metadata)
        with pytest.raises(TypeError):
            p.counter("invalid", {"flag": True})
        p.event("valid", attributes={"zero": 0, "none": None, "flag": False})
    records = read_trace(session.result.rank_trace)["traceEvents"]
    assert not any(e["name"] == "invalid" for e in records)
    assert next(e["args"] for e in records if e["name"] == "valid") == {
        "zero": 0,
        "none": None,
        "flag": False,
    }


@pytest.mark.parametrize("sync", [True, False])
def test_decorators_preserve_results_and_attribute_interleaved_async_tasks(
    tmp_path, sync
):
    ready = asyncio.Event()

    @p.annotate(name="async", sync=sync)
    async def work(v):
        p.event("before", attributes={"v": v})
        await ready.wait()
        p.event("after", attributes={"v": v})
        return jnp.asarray(v + 1)

    @p.annotate(name="sync", sync=sync)
    def twice(v):
        return 2 * v

    async def run():
        jobs = [asyncio.create_task(work(v), name=f"task-{v}") for v in range(3)]
        await asyncio.sleep(0)
        ready.set()
        return [int(twice(v)) for v in await asyncio.gather(*jobs)]

    with p.Profiler(tmp_path, level="basic") as session:
        assert asyncio.run(run()) == [2, 4, 6]
    records = read_trace(session.result.rank_trace)["traceEvents"]
    before = {e["args"]["v"]: e["tid"] for e in records if e["name"] == "before"}
    assert len(set(before.values())) == 3
    assert before == {e["args"]["v"]: e["tid"] for e in records if e["name"] == "after"}
    assert len([e for e in records if e["name"] == "async" and e["ph"] == "X"]) == 3
    assert int(twice(3)) == 6


def test_budget_drops_are_counted_and_unfinished_spans_are_reported(tmp_path):
    opts = p.ProfileOptions(output_dir=str(tmp_path), max_events=3, max_lanes=1)
    with pytest.raises(ProfileError, match="open"):
        with p.Profiler(options=opts) as session:
            delayed = p.span("unfinished")
            delayed.__enter__()
            with ThreadPoolExecutor(1) as worker:
                worker.submit(lambda: p.event("other-lane")).result()
            for n in range(10):
                p.event("kept", attributes={"number": n})
    delayed.__exit__(None, None, None)
    meta = json.loads(session.result.manifest_path.read_text())["recording"]
    assert (
        meta["recorded_events"] == 3
        and meta["dropped_events"] == 8
        and meta["events_without_lane"] == 1
    )
    assert read_trace(session.result.trace_path)["neuralqx"]["data_loss"]
