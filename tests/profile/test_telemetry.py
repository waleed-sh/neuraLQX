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


"""Telemetry parsing and cleanup without depending on NVIDIA hardware."""

import threading
from types import SimpleNamespace

import pytest

from neuralqx.profile import ProfileError
from neuralqx.profile import ProfileOptions
from neuralqx.profile import Profiler
from neuralqx.profile.telemetry.providers import NvidiaSmiProvider
from neuralqx.profile.telemetry.providers import NvmlProvider
from neuralqx.profile.telemetry.providers import Reading
from neuralqx.profile.telemetry.sampler import TelemetrySampler


def test_nvidia_smi_units_and_missing_values():
    readings = NvidiaSmiProvider.parse(
        "GPU-abc, 80, 10, 1024, 8192, 50, 123.5, 1500, [N/A]\n"
    )
    assert readings[0].uuid == "GPU-abc"
    assert readings[0].values["memory_used_bytes"] == 1024**3
    assert readings[0].values["power_watts"] == 123.5
    assert "clock_memory_mhz" not in readings[0].values


def test_smi_command_is_read_only_and_has_a_timeout(monkeypatch):
    monkeypatch.setattr(
        "neuralqx.profile.telemetry.providers.shutil.which",
        lambda _: "/usr/bin/nvidia-smi",
    )
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(
            stdout="GPU-abc, 80, 10, 1024, 8192, 50, 123.5, 1500, 1200\n"
        )

    monkeypatch.setattr("neuralqx.profile.telemetry.providers.subprocess.run", run)
    provider = NvidiaSmiProvider(("GPU-abc",), 0.2)
    provider.sample()
    command, kwargs = calls[0]
    assert "--id=GPU-abc" in command
    assert command[1].startswith("--query-gpu=")
    assert kwargs["timeout"] == 0.2
    assert "shell" not in kwargs


@pytest.mark.parametrize(
    "payload", ["", "GPU-abc, 1", "GPU-abc, invalid, 0, 1, 1, 1, 1, 1, 1"]
)
def test_malformed_smi_output_is_reported(payload):
    with pytest.raises(ProfileError):
        NvidiaSmiProvider.parse(payload)


def test_sampler_runs_queries_off_application_thread_and_closes_provider(monkeypatch):
    queried = threading.Event()
    closed = threading.Event()
    threads = []

    class Provider:
        name = "fake"

        def __init__(self, *args):
            pass

        def sample(self):
            threads.append(threading.get_ident())
            queried.set()
            return [Reading("GPU-test", {"power_watts": 12})]

        def close(self):
            closed.set()

    monkeypatch.setattr("neuralqx.profile.telemetry.sampler.NvmlProvider", Provider)
    samples = []
    sampler = TelemetrySampler(
        ProfileOptions(telemetry="nvml"), lambda *args: samples.append(args)
    )
    sampler.start()
    assert queried.wait(2)
    sampler.stop()
    assert closed.is_set()
    assert all(thread != threading.get_ident() for thread in threads)
    assert not sampler.thread.is_alive()


def test_auto_provider_unavailability_is_visible_and_explicit_request_fails(
    tmp_path, monkeypatch
):
    def unavailable(*args):
        raise ProfileError("Unavailable for test")

    monkeypatch.setattr("neuralqx.profile.telemetry.sampler.NvmlProvider", unavailable)
    monkeypatch.setattr(
        "neuralqx.profile.telemetry.sampler.NvidiaSmiProvider", unavailable
    )
    sampler = TelemetrySampler(ProfileOptions(telemetry="auto"), lambda *args: None)
    sampler.start()
    sampler.stop()
    assert len(sampler.status()["failures"]) == 2
    assert sampler.status()["provider"] is None
    with pytest.raises(ProfileError, match="Requested telemetry"):
        with Profiler(
            tmp_path,
            options=ProfileOptions(level="basic", telemetry="nvml"),
            rank=0,
            world_size=1,
        ):
            pass


def test_nvml_device_selection_units_and_unsupported_metrics(monkeypatch):
    calls = []

    class Unsupported(Exception):
        pass

    class Denied(Exception):
        pass

    def power(handle):
        raise Unsupported()

    api = SimpleNamespace(
        nvmlInit=lambda: calls.append("init"),
        nvmlShutdown=lambda: calls.append("shutdown"),
        nvmlDeviceGetHandleByUUID=lambda uuid: calls.append(uuid) or "handle",
        nvmlDeviceGetUUID=lambda handle: b"GPU-selected",
        nvmlDeviceGetUtilizationRates=lambda handle: SimpleNamespace(gpu=70, memory=25),
        nvmlDeviceGetMemoryInfo=lambda handle: SimpleNamespace(used=1024, total=2048),
        nvmlDeviceGetTemperature=lambda handle, kind: 55,
        nvmlDeviceGetPowerUsage=power,
        nvmlDeviceGetClockInfo=lambda handle, kind: 1500 if kind == 1 else 2000,
        NVMLError_NotSupported=Unsupported,
        NVMLError_NoPermission=Denied,
        NVML_TEMPERATURE_GPU=0,
        NVML_CLOCK_SM=1,
        NVML_CLOCK_MEM=2,
    )
    monkeypatch.setattr(
        "neuralqx.profile.telemetry.providers.import_module", lambda name: api
    )
    provider = NvmlProvider(("GPU-selected",))
    reading = provider.sample()[0]
    provider.close()
    provider.close()
    assert calls == ["init", "GPU-selected", "shutdown"]
    assert reading.uuid == "GPU-selected"
    assert reading.values["memory_used_bytes"] == 1024
    assert reading.values["clock_sm_mhz"] == 1500
    assert "power_watts" not in reading.values
