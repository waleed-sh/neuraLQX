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


"""Collector failures, clipping and telemetry units remain observable in completed captures."""

import asyncio
import json
import threading
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from neuralqx import profile as p
from neuralqx.profile.telemetry.providers import NvidiaSmiProvider
from neuralqx.profile.telemetry.providers import NvmlProvider
from neuralqx.profile.telemetry.providers import Reading
from neuralqx.profile.telemetry.sampler import TelemetrySampler
from neuralqx.profile.trace.io import iter_events


@pytest.mark.parametrize("provider_policy", ["nvml", "auto"])
def test_query_failure_keeps_successful_midpoints_counter_units_and_cleanup(
    tmp_path, monkeypatch, provider_policy
):
    recording = threading.Event()
    done = threading.Event()
    calls = []

    class Provider:
        name = "nvml"

        def __init__(self, devices):
            assert devices == ("GPU-sim",)

        def sample(self):
            calls.append(threading.current_thread())
            if len(calls) == 1:
                assert recording.wait(timeout=5)
                return []
            if len(calls) > 2:
                raise RuntimeError("sensor unavailable")
            return [Reading("GPU-sim", {"memory_used_bytes": 3145728, "power_w": 21.5})]

        def close(self):
            done.set()

    monkeypatch.setattr("neuralqx.profile.telemetry.sampler.NvmlProvider", Provider)
    opts = p.ProfileOptions(
        telemetry=provider_policy,
        telemetry_devices=("GPU-sim",),
        telemetry_interval_s=0.005,
    )
    profiler = p.Profiler(tmp_path, options=opts)
    profiler.start()
    try:
        recording.set()
        # A late query from a preceding window must not be attributed to this window.
        profiler._emit_telemetry(Reading("previous", {"power_w": 9}), 0, 1)
        assert done.wait(timeout=3)
    finally:
        if provider_policy == "auto":
            result = profiler.stop()
        else:
            with pytest.raises(p.ProfileError, match="sensor unavailable"):
                profiler.stop()
            result = profiler.result
    manifest = json.loads(result.manifest_path.read_text())
    assert manifest["status"] == ("ok" if provider_policy == "auto" else "error")
    status = manifest["telemetry"][0]
    assert status["samples"] == 2 and status["timestamps"] == "query_midpoint"
    assert any("sensor unavailable" in reason for reason in status["failures"])
    counters = {
        e["name"]: e
        for e in iter_events(result.trace_path)
        if e.get("cat") == "gpu.telemetry"
    }
    assert set(counters) == {"memory_used_bytes", "power_w", "query_duration_ns"}
    assert counters["power_w"]["args"]["value"] == 21.5
    assert counters["memory_used_bytes"]["args"]["value"] == 3145728
    assert counters["query_duration_ns"]["args"]["value"] >= 0
    assert len({event["ts"] for event in counters.values()}) == 1
    assert all(t is not threading.current_thread() for t in calls)


def test_device_discovery_closes_library_on_empty_inventory(monkeypatch):
    lifecycle = []
    api = SimpleNamespace(
        nvmlInit=lambda: lifecycle.append("open"),
        nvmlShutdown=lambda: lifecycle.append("close"),
        nvmlDeviceGetCount=lambda: 0,
    )
    monkeypatch.setattr(
        "neuralqx.profile.telemetry.providers.import_module", lambda _: api
    )
    with pytest.raises(p.ProfileError, match="no selected"):
        NvmlProvider(())
    assert lifecycle == ["open", "close"]

    def missing(name):
        raise ImportError(name)

    monkeypatch.setattr("neuralqx.profile.telemetry.providers.import_module", missing)
    with pytest.raises(p.ProfileError, match="requires"):
        NvmlProvider(())
    monkeypatch.setattr(
        "neuralqx.profile.telemetry.providers.shutil.which", lambda _: None
    )
    with pytest.raises(p.ProfileError, match="PATH"):
        NvidiaSmiProvider((), 1)
    reading = NvidiaSmiProvider.parse("\nGPU-0,nan,inf,-inf,N/A,N/A,N/A,12,10\n")[0]
    assert set(reading.values.values()) == {12, 10}
    with pytest.raises(p.ProfileError, match="UUID"):
        NvidiaSmiProvider.parse("N/A,1,1,1,1,1,1,1,1")


def test_cancellation_discards_in_flight_query_and_closes_provider(monkeypatch):
    started = threading.Event()
    release = threading.Event()
    samples = []

    class Provider:
        name = "nvml"

        def __init__(self, devices):
            pass

        def sample(self):
            started.set()
            assert release.wait(3)
            return [Reading("GPU", {"power_w": 2})]

        def close(self):
            raise RuntimeError("device lost")

    monkeypatch.setattr("neuralqx.profile.telemetry.sampler.NvmlProvider", Provider)
    t = TelemetrySampler(
        p.ProfileOptions(telemetry="nvml"), lambda *args: samples.append(args)
    )
    t.start()
    try:
        assert started.wait(3)
        t.request_stop()
    finally:
        release.set()
        t.stop()
    assert samples == [] and t.status()["samples"] == 1
    assert any("shutdown" in s and "device lost" in s for s in t.status()["failures"])


def test_span_crossing_schedule_boundary_clips_to_active_window(tmp_path):
    with p.Profiler(
        tmp_path, schedule=p.Schedule(active=1, wait=1, warmup=0, repeat=1)
    ) as profiler:
        profiler.step()
        marker = p.span("crosses")
        with marker:
            profiler.step(wait_for=jnp.asarray(2))

        @p.annotate()
        async def unrecorded():
            return 42

        assert asyncio.run(unrecorded()) == 42
    rows = list(iter_events(profiler.result.trace_path))
    row = next(r for r in rows if r.get("name") == "crosses")
    assert row["args"]["clipped_at_boundary"] and row["dur"] >= 0
    assert all("unrecorded" not in r.get("name", "") for r in rows)


@pytest.mark.parametrize(
    "kw",
    [
        {"run_id": " "},
        {"jax_host_tracer_level": 4},
        {"jax_python_tracer_level": True},
        {"nvtx": 0},
        {"repeat": -1},
        {"telemetry_scope": "node"},
    ],
)
def test_bad_option_values_fail_before_installing_a_collector(kw):
    with pytest.raises(ValueError):
        p.ProfileOptions(**kw)


def test_idle_owner_rejects_stop_and_invalid_decorators(tmp_path):
    with pytest.raises(p.ProfileStateError):
        p.Profiler(tmp_path).stop()
    with pytest.raises(TypeError):
        p.annotate(sync=1)

    def generator():
        yield 1

    with pytest.raises(TypeError):
        p.annotate(generator)


def test_names_lanes_and_drops_remain_bounded_with_overlapping_workers(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    barrier = threading.Barrier(6)
    with p.Profiler(
        tmp_path, options=p.ProfileOptions(max_lanes=1, max_events=64)
    ) as cap:
        p.event("owner")

        def trace_worker(i):
            barrier.wait(timeout=5)
            with p.span(f"worker-{i}"):
                p.counter("hits", {"i": i})
            # A device or telemetry producer uses bounded buffers independently of application lanes.
            cap._recorder.append(
                {"name": "producer", "ph": "i", "pid": 2, "tid": i, "ts": 0}
            )

        with ThreadPoolExecutor(6) as pool:
            list(pool.map(trace_worker, range(6)))
    m = json.loads(cap.result.manifest_path.read_text())["recording"]
    assert m["events_without_lane"] == 12 and m["dropped_events"] >= 12
    assert m["unfinished_spans"] == 0 and m["lanes"] == 1
    assert all(
        not e.get("name", "").startswith("worker-")
        for e in iter_events(cap.result.rank_trace)
    )


@pytest.mark.parametrize("stage", ["enter", "exit"])
def test_failed_native_annotation_closes_the_application_span(tmp_path, stage):
    from neuralqx.profile._instrumentation import _Region

    class Native:
        def __enter__(self):
            if stage == "enter":
                raise RuntimeError("native entry")

        def __exit__(self, *args):
            if stage == "exit":
                raise RuntimeError("native exit")

    collector = SimpleNamespace(annotation=lambda *a, **kw: Native())
    session = SimpleNamespace(_recording_window=SimpleNamespace(collector=collector))
    with p.Profiler(tmp_path) as capture:
        with pytest.raises(RuntimeError, match="native"):
            with _Region(session, "region", "native-test", {}):
                pass
    assert (
        json.loads(capture.result.manifest_path.read_text())["recording"][
            "unfinished_spans"
        ]
        == 0
    )


def test_native_alignment_failure_leaves_readable_rank_diagnostics(
    tmp_path, monkeypatch
):
    from neuralqx.profile.backends.jax import JaxCollector

    def missing(self):
        raise ValueError("unusable anchor")

    monkeypatch.setattr(JaxCollector, "calibrate", missing)
    cap = p.Profiler(tmp_path, level="trace")
    with pytest.raises(p.ProfileError, match="unusable anchor"):
        with cap:
            p.event("work")
    m = json.loads(cap.result.manifest_path.read_text())
    assert m["status"] == "error" and "unusable anchor" in m["windows"][0]["error"]
    assert any(e.get("name") == "work" for e in iter_events(cap.result.rank_trace))


def test_span_created_in_one_window_can_enter_after_recording_finishes(tmp_path):
    with p.Profiler(tmp_path, schedule=p.Schedule(active=1, warmup=0, repeat=1)) as cap:
        deferred = p.span("late")
        cap.step()
        with deferred:
            pass
    assert all(r.get("name") != "late" for r in iter_events(cap.result.rank_trace))


@pytest.mark.parametrize("synchronize", ["none", "boundary"])
def test_explicit_stop_waits_only_under_the_requested_policy(
    tmp_path, monkeypatch, synchronize
):
    import jax

    pending = {"independent": jnp.arange(3)}
    waits = []
    monkeypatch.setattr(jax, "block_until_ready", lambda tree: waits.append(tree))
    cap = p.Profiler(
        tmp_path, options=p.ProfileOptions(synchronize=synchronize)
    ).start()
    result = cap.stop(wait_for=pending)
    assert cap.stop() is result
    expected_wait = synchronize == "boundary"
    assert len(waits) == int(expected_wait)
    if expected_wait:
        assert waits[0] is pending
    (window,) = json.loads(result.manifest_path.read_text())["windows"]
    assert window["completion_waited"] is expected_wait
    fences = [
        e
        for e in iter_events(result.rank_trace)
        if e.get("name") == "wait_for_completion"
    ]
    assert len(fences) == int(expected_wait)
