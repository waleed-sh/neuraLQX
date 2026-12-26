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


"""Behavior of explicit sessions and application instrumentation."""

import asyncio
import gzip
import json
import threading

import pytest

import jax
from neuralqx.profile import ProfileOptions
from neuralqx.profile import Profiler
from neuralqx.profile import Schedule
from neuralqx.profile import _state
from neuralqx.profile import annotate
from neuralqx.profile import event
from neuralqx.profile import span
from neuralqx.profile.trace.io import read_json


def trace(profiler):
    with gzip.open(profiler.result.trace_path, "rt") as stream:
        return json.load(stream)


def basic(tmp_path, **kwargs):
    return Profiler(tmp_path, level="basic", rank=0, world_size=1, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_events": 0},
        {"max_lanes": True},
        {"timeout_s": float("inf")},
        {"run_id": "../escape"},
        {"level": "deep"},
        {"warmup_steps": 1},
        {"jax_python_tracer_level": 4},
        {"nvtx": 1},
        {"telemetry_devices": ["0"]},
    ],
)
def test_invalid_options(kwargs):
    with pytest.raises(ValueError):
        ProfileOptions(**kwargs)


def test_threads_and_async_tasks_get_independent_lanes(tmp_path):
    @annotate
    async def task():
        with span("task_body"):
            await asyncio.sleep(0.01)

    async def tasks():
        await asyncio.gather(task(), task())

    def thread_body():
        with span("thread_body"):
            event("thread_event")

    with basic(tmp_path) as p:
        thread = threading.Thread(target=thread_body, name="worker")
        thread.start()
        asyncio.run(tasks())
        thread.join()
    events = trace(p)["traceEvents"]
    task_lanes = {
        record["tid"] for record in events if record.get("name") == "task_body"
    }
    worker_lanes = {
        record["tid"] for record in events if record.get("name") == "thread_body"
    }
    assert len(task_lanes) == 2
    assert len(worker_lanes) == 1
    assert not task_lanes & worker_lanes


def test_schedule_and_boundary_waits_do_not_synchronize_each_span(
    tmp_path, monkeypatch
):
    waits = []
    monkeypatch.setattr(jax, "block_until_ready", lambda result: waits.append(result))
    schedule = Schedule(wait=1, warmup=1, active=2, repeat=2)
    with basic(tmp_path, schedule=schedule) as p:
        for index in range(8):
            with span(f"iteration-{index}"):
                pass
            p.step(wait_for=index)
    assert waits == [0, 1, 3, 4, 5, 7]
    names = {record["name"] for record in trace(p)["traceEvents"]}
    assert {f"iteration-{index}" for index in (2, 3, 6, 7)} <= names
    assert not {f"iteration-{index}" for index in (0, 1, 4, 5)} & names
    manifest = read_json(p.result.manifest_path)
    assert len(manifest["windows"]) == 2


def test_explicit_decorator_sync_and_coroutine_execution(tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(
        jax, "block_until_ready", lambda result: waits.append(result) or result
    )

    @annotate(sync=True)
    def synchronous():
        return 1

    @annotate(sync=True)
    async def asynchronous():
        await asyncio.sleep(0)
        return 2

    assert synchronous() == 1
    with basic(tmp_path):
        synchronous()
        asyncio.run(asynchronous())
    assert waits == [1, 2]


def test_original_workload_exception_survives_export_failure(tmp_path, monkeypatch):
    def fail(*args):
        raise OSError("disk full")

    monkeypatch.setattr("neuralqx.profile.session.export_rank", fail)
    with pytest.raises(LookupError, match="workload") as error:
        with basic(tmp_path):
            raise LookupError("workload")
    assert "disk full" in " ".join(error.value.__notes__)
    assert _state.active is None


def test_options_snapshot_occurs_at_entry(tmp_path):
    from neuralqx import config

    p = Profiler(tmp_path, rank=0, world_size=1)
    with config.patch(profile_level="basic"):
        with p:
            with config.patch(profile_level="off"):
                event("still-recorded")
    assert "still-recorded" in {record["name"] for record in trace(p)["traceEvents"]}


def test_run_ids_never_reuse_existing_rank_output(tmp_path):
    with basic(tmp_path, run_id="unique"):
        event("original")
    with pytest.raises(FileExistsError):
        basic(tmp_path, run_id="unique").start()
    assert _state.active is None


def test_nvtx_cleanup_failure_preserves_workload_exception(tmp_path, monkeypatch):
    class Domain:
        def start_range(self, **kwargs):
            return 17

        def end_range(self, handle):
            assert handle == 17
            raise RuntimeError("NVTX failed")

    from types import SimpleNamespace

    module = SimpleNamespace(get_domain=lambda name: Domain())
    monkeypatch.setattr(
        "neuralqx.profile.backends.nvtx.import_module", lambda name: module
    )
    options = ProfileOptions(level="basic", nvtx=True)
    with pytest.raises(LookupError, match="original") as exception:
        with Profiler(tmp_path, options=options, rank=0, world_size=1):
            with span("failing"):
                raise LookupError("original")
    assert "NVTX" in " ".join(exception.value.__notes__)
    assert _state.active is None
