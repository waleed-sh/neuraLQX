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


"""Environment precedence, cache identities, hook delivery and thread isolation."""

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
from threading import Barrier

import pytest

from neuralqx.config import ConfigError
from neuralqx.config import ConfigManager
from neuralqx.config import ConfigMutability as M
from neuralqx.config import ConfigOption
from neuralqx.config import ConfigSource as S
from neuralqx.config import ConfigValidationError
from neuralqx.config import UnknownOptionError


def manager():
    cfg = ConfigManager()
    cfg.define_int(
        "size",
        default=2,
        doc="Batch size",
        env_default=("NQX_TEST_BATCH", "NQX_TEST_FALLBACK"),
        env_force="NQX_TEST_FORCE",
        role="model",
        mutability=M.RUNTIME,
    )
    cfg.define_string(
        "label",
        default="long description",
        doc="",
        role="metadata",
        include_in_fingerprint=False,
        mutability=M.RUNTIME,
    )
    cfg.define_bool("compiled", default=True, doc="", mutability=M.STARTUP)
    cfg.define_int("fixed", default=7, doc="", mutability=M.IMMUTABLE)
    return cfg


def test_precedence_force_invalid_environment_and_registration_snapshot(monkeypatch):
    monkeypatch.setenv("NQX_TEST_FALLBACK", "5")
    monkeypatch.setenv("NQX_TEST_BATCH", "6")
    cfg = manager()
    assert (cfg.read("size"), cfg.value_source("size")) == (6, S.ENV_DEFAULT)
    monkeypatch.setenv("NQX_TEST_BATCH", "13")
    assert cfg.size == 6
    cfg.update("size", "8")
    assert (cfg.size, cfg.value_source("size")) == (8, S.USER)
    with cfg.thread_local("size", 11):
        assert (cfg.size, cfg.value_source("size")) == (11, S.THREAD_LOCAL)
        assert cfg.read("size", thread_local=False) == 8
    assert cfg.clear_override("size") == 6
    monkeypatch.setenv("NQX_TEST_FORCE", "0")
    forced = manager()
    assert (forced.size, forced.value_source("size")) == (0, S.ENV_FORCE)
    assert not forced.is_runtime_mutable("size")
    for local in (True, False):
        with pytest.raises(ConfigError, match="forced"):
            forced.set("size", 3, thread_local=local)
    monkeypatch.setenv("NQX_TEST_FORCE", "bad")
    with pytest.raises(ConfigValidationError, match="NQX_TEST_FORCE"):
        manager()


def test_runtime_lock_and_immutable_options_leave_effective_values_intact():
    cfg = manager()
    assert "size" in dir(cfg) and "options=4" in repr(cfg)
    assert cfg.options_by_mutability()[M.RUNTIME] == ("label", "size")
    assert cfg.options_by_role()["model"] == ("size",)
    with pytest.raises(AttributeError):
        cfg.typo = False
    with pytest.raises(AttributeError):
        _ = cfg.typo
    with pytest.raises(UnknownOptionError):
        cfg.get("absent")
    for name in ("fixed", "compiled"):
        with pytest.raises(ConfigError):
            cfg.set(name, 1, thread_local=True)
    with pytest.raises(ConfigError, match="immutable"):
        cfg.clear_override("fixed")
    cfg.compiled = False
    cfg.lock_runtime()
    assert cfg.runtime_locked
    with pytest.raises(ConfigError, match="locked"):
        cfg.compiled = True
    cfg.size = 10
    cfg.unlock_runtime_for_testing()
    assert cfg.clear_override("compiled")
    assert cfg.size == 10


def test_nested_attempts_restore_values_sources_fingerprints_and_emit_once_per_change():
    cfg = manager()
    history, global_events = [], []
    cfg.add_hook("size", history.append, run_immediately=True)
    cfg.add_global_hook(global_events.append)
    base = cfg.fingerprint()
    cfg.size = 5
    cfg.size = 5
    digest = cfg.fingerprint()
    assert digest != base
    with cfg.patch({"size": 6, "label": "outer"}):
        assert cfg.fingerprint() != digest
        with cfg.patch(size=7, thread_local=True):
            assert cfg.fingerprint(thread_local=True) != cfg.fingerprint()
            with cfg.thread_local("size", 8):
                assert cfg.user_overrides(thread_local=True) == {"size": 8}
                assert cfg.user_overrides() == {"size": 6, "label": "outer"}
            assert cfg.size == 7
        with pytest.raises(ConfigValidationError):
            with cfg.patch(size=10, label="inner", compiled="invalid"):
                pytest.fail("invalid update entered the context")
        assert cfg.size == 6 and cfg.label == "outer"
    assert cfg.size == 5 and cfg.label == "long description"
    assert cfg.value_source("size") == S.USER and cfg.fingerprint() == digest
    assert [(e.old_value, e.new_value) for e in history] == [
        (2, 2),
        (2, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (8, 7),
        (7, 6),
        (6, 10),
        (10, 6),
        (6, 5),
    ]
    assert [e for e in global_events if e.name == "size"] == history[1:]
    assert history[2].source is S.PATCH and history[3].thread_local


def test_concurrent_runtime_overrides_are_unobservable_to_other_threads():
    cfg = manager()
    barrier = Barrier(2, timeout=5)

    def worker(value):
        with cfg.thread_local("size", value):
            barrier.wait()
            result = (
                cfg.get("size"),
                cfg.get("size", thread_local=False),
                cfg.fingerprint(thread_local=True),
            )
            barrier.wait()
        return result, cfg.user_overrides(thread_local=True)

    with ThreadPoolExecutor(2) as pool:
        result = list(pool.map(worker, [8, 12]))
    assert [x[0][:2] for x in result] == [(8, 2), (12, 2)]
    assert result[0][0][2] != result[1][0][2]
    assert all(x[1] == {} for x in result) and cfg.size == 2


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((None, 2), {}),
        (("size", 2), {"label": "x"}),
        (({}, 2), {}),
        (("size",), {}),
        (({},), {"size": 3}),
    ],
)
def test_ambiguous_patch_forms_are_rejected_before_mutation(args, kwargs):
    cfg = manager()
    with pytest.raises(TypeError):
        with cfg.patch(*args, **kwargs):
            pytest.fail("invalid patch entered")
    assert cfg.user_overrides() == {}


@pytest.mark.parametrize(
    "current,env,width", [(True, True, 48), (False, False, 4), (True, False, 2)]
)
def test_reporting_read_only_snapshots_and_cache_identity(current, env, width):
    cfg = manager()
    digest = cfg.fingerprint()
    with cfg.patch("label", "wrapped\nvalue"):
        assert cfg.fingerprint() == digest
        buffer = StringIO()
        table = cfg.show(
            file=buffer, include_current=current, include_env=env, max_cell_width=width
        )
        assert buffer.getvalue() == table + "\n"
        assert ("effective" in table) == current and ("NQX_TEST_FORCE" in table) == env
        assert ("..." in table) == (width == 4)
        snapshot = cfg.snapshot()
        snapshot["size"] = -9
        assert cfg.size == 2
        meta = cfg.describe_option("label")
        assert (
            meta["effective_value"] == "wrapped\nvalue"
            and not meta["include_in_fingerprint"]
        )
    assert cfg.values == cfg.snapshot()
    normalized = ConfigManager()
    normalized.register_option(ConfigOption("level", "2", "", parser=int))
    assert normalized.level == 2 and normalized.describe_option("level")["default"] == 2
