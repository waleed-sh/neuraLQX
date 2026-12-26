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


"""Keep environment, thread-local and session views of all capture controls consistent."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields

import pytest

from neuralqx.config import ConfigManager
from neuralqx.config import ConfigSource
from neuralqx.config import ConfigValidationError
from neuralqx.config import _register_default_options
from neuralqx.profile.options import ProfileOptions


def profile_manager():
    cfg = ConfigManager()
    _register_default_options(cfg)
    return cfg


# Independently chosen non-default settings exercise every declaration through
# its documented environment spelling and the immutable session snapshot.
OPTIONS = {
    "level": ("TRACE", "trace"),
    "output_dir": ("out/traces", "out/traces"),
    "run_id": ("cpu-reference", "cpu-reference"),
    "coordinator_address": ("localhost:9123", "localhost:9123"),
    "timeout_s": ("0.63", 0.63),
    "clock_samples": ("3", 3),
    "max_events": ("500", 500),
    "max_lanes": ("9", 9),
    "jax_host_tracer_level": ("3", 3),
    "jax_python_tracer_level": ("1", 1),
    "nvtx": ("yes", True),
    "telemetry_interval_s": (".225", 0.225),
    "nvidia_smi_timeout_s": ("3.5", 3.5),
    "max_trace_bytes": ("8192", 8192),
    "wait_steps": ("2", 2),
    "warmup_steps": ("1", 1),
    "active_steps": ("3", 3),
    "repeat": ("2", 2),
    "skip_first": ("1", 1),
    "detail": ("Developer", "developer"),
    "transport": (" OFFLINE ", "offline"),
    "telemetry": ("NVML", "nvml"),
    "telemetry_scope": ("Rank", "rank"),
    "synchronize": ("none", "none"),
    "telemetry_devices": (" GPU-3, 0 ", ("GPU-3", "0")),
}


def test_environment_to_session_snapshot_and_complete_schedule(monkeypatch):
    cfg = profile_manager()
    digest = cfg.fingerprint()
    assert ProfileOptions.from_config(cfg).make_schedule() is None
    monkeypatch.setenv("NEURALQX_PROFILE", "on")
    for name, (raw, _) in OPTIONS.items():
        monkeypatch.setenv(f"NEURALQX_PROFILE_{name.upper()}", raw)
    cfg = profile_manager()
    opts = ProfileOptions.from_config(cfg)
    assert {f.name for f in fields(opts)} == set(OPTIONS)
    assert cfg.profile and cfg.fingerprint() == digest
    for name, (_, expected) in OPTIONS.items():
        assert getattr(opts, name) == expected
        key = f"profile_{name}"
        assert cfg.value_source(key) is ConfigSource.ENV_DEFAULT
        info = cfg.describe_option(key)
        assert (
            info["role"] == "profiling"
            and info["runtime_mutable"]
            and not info["include_in_fingerprint"]
        )
    schedule = opts.make_schedule()
    expected = (
        ["wait"]
        + (["wait", "wait", "warmup", "record", "record", "record"] * 2)
        + ["wait", "wait"]
    )
    assert [schedule.action(i).value for i in range(len(expected))] == expected


@pytest.mark.parametrize(
    "key,invalid",
    [
        ("timeout_s", 0),
        ("timeout_s", float("inf")),
        ("telemetry_interval_s", float("nan")),
        ("nvidia_smi_timeout_s", -0.1),
        ("jax_host_tracer_level", 0),
        ("jax_host_tracer_level", 4),
        ("jax_python_tracer_level", 2),
        ("max_lanes", 0),
        ("max_events", -3),
        ("max_trace_bytes", 0),
        ("clock_samples", 0),
        ("wait_steps", -1),
        ("warmup_steps", -1),
        ("repeat", -1),
        ("skip_first", -1),
        ("active_steps", -1),
        ("active_steps", 1.9),
        ("detail", "full"),
        ("transport", "gather"),
        ("telemetry", "cuda"),
        ("synchronize", "every-step"),
        ("telemetry_scope", "all"),
        ("telemetry_devices", [4]),
        ("output_dir", ""),
    ],
)
def test_invalid_capture_settings_cannot_replace_the_previous_snapshot(key, invalid):
    cfg = profile_manager()
    before = ProfileOptions.from_config(cfg)
    with pytest.raises(ConfigValidationError):
        cfg.set("profile_" + key, invalid)
    assert ProfileOptions.from_config(cfg) == before


def test_runtime_snapshot_survives_nested_overrides_and_other_threads():
    cfg = profile_manager()
    cfg.lock_runtime()
    with cfg.patch(profile_active_steps=2, profile_repeat=0):
        with cfg.thread_local("profile_wait_steps", 1):
            local = ProfileOptions.from_config(cfg)
            with ThreadPoolExecutor(1) as pool:
                global_view = pool.submit(ProfileOptions.from_config, cfg).result()
        assert local.wait_steps == 1 and global_view.wait_steps == 0
    assert [local.make_schedule().action(i).value for i in range(7)] == [
        "wait",
        "record",
        "record",
    ] * 2 + ["wait"]
    with cfg.patch(profile_skip_first=1):
        with pytest.raises(ValueError, match="active_steps"):
            ProfileOptions.from_config(cfg)
