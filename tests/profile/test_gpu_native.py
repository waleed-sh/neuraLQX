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


"""Real JAX profiling and GPU kernel and sensor capture on accelerator runners."""

import json
import time

import jax.numpy as jnp
import pytest

import jax
from neuralqx.profile import ProfileOptions
from neuralqx.profile import Profiler
from neuralqx.profile import _state
from neuralqx.profile import compiled_scope
from neuralqx.profile.trace.io import iter_events


def compiled_work():
    @jax.jit
    def work(x):
        with compiled_scope("profile_matmul"):
            return jnp.sin(x @ x)

    x = jnp.ones((64, 64), dtype=jnp.float32)
    work(x).block_until_ready()
    return work, x


def test_failed_start_never_stops_an_external_jax_profiler(tmp_path):
    jax.profiler.start_trace(str(tmp_path / "external"))
    try:
        with pytest.raises(RuntimeError, match="already been started"):
            with Profiler(tmp_path / "ours", level="trace"):
                pass
        assert _state.active is None
        with jax.profiler.TraceAnnotation("external-still-owns-capture"):
            pass
    finally:
        jax.profiler.stop_trace()
    assert list((tmp_path / "external").rglob("*.trace.json.gz"))


@pytest.mark.gpu
def test_gpu_kernel_lanes_when_hardware_is_available(tmp_path):
    work, x = compiled_work()
    with Profiler(tmp_path, level="trace", wait_for=lambda: result) as p:
        result = work(x)
    records = list(iter_events(p.result.trace_path))
    gpu_pids = {
        record["pid"]
        for record in records
        if record.get("name") == "process_name"
        and "GPU" in record.get("args", {}).get("name", "")
    }
    assert gpu_pids
    assert any(
        record.get("ph") == "X" and record["pid"] in gpu_pids for record in records
    )


@pytest.mark.gpu
def test_gpu_management_readings_are_exported_in_physical_units(tmp_path):
    options = ProfileOptions(telemetry="auto", telemetry_interval_s=0.05)
    with Profiler(tmp_path, options=options) as capture:
        sampler = capture._sampler
        if sampler.provider is None:
            pytest.skip(
                "No NVIDIA management provider available: "
                + ", ".join(sampler.failures)
            )
        deadline = time.monotonic() + 10
        while not capture._telemetry_devices and time.monotonic() < deadline:
            time.sleep(0.02)
    (status,) = json.loads(capture.result.manifest_path.read_text())["telemetry"]
    assert status["samples"] >= 1 and status["timestamps"] == "query_midpoint"
    counters = [
        r
        for r in iter_events(capture.result.rank_trace)
        if r.get("cat") == "gpu.telemetry"
    ]
    assert counters, status
    by_device = {}
    for event in counters:
        assert event["ph"] == "C" and event["ts"] >= 0
        by_device.setdefault(event["pid"], {})[event["name"]] = event["args"]["value"]
    for readings in by_device.values():
        assert readings["query_duration_ns"] >= 0
        assert set(readings).difference({"query_duration_ns"})
        if "memory_used_bytes" in readings and "memory_total_bytes" in readings:
            assert 0 <= readings["memory_used_bytes"] <= readings["memory_total_bytes"]
        if "utilization_gpu_percent" in readings:
            assert 0 <= readings["utilization_gpu_percent"] <= 100
