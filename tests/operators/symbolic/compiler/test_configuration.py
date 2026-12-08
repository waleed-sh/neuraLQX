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


"""Configuration precedence, failure recovery and specialization fingerprints."""

import io
import os
from unittest.mock import patch

import pytest

from neuralqx.operator.symbolic import configs as cfg


@pytest.fixture
def settings():
    class LocalSettings(cfg.ConfigManager):
        _instance = None
        PREFIX = "NQX_TEST_OPTION_"

    # Registering options publishes environment values. Confine these to the test.
    with patch.dict(os.environ):
        yield LocalSettings()


@pytest.mark.parametrize(
    "parser,val,expected",
    [
        (cfg.parse_bool, " No ", False),
        (cfg.parse_bool, "On", True),
        (cfg.parse_bool, 0, False),
        (cfg.parse_bool, True, True),
        (cfg.parse_int, "-12", -12),
        (cfg.parse_float, "0.125", 0.125),
        (cfg.parse_optional_int, None, None),
        (cfg.parse_optional_int, "null", None),
        (cfg.parse_optional_int, " 3 ", 3),
        (cfg.parse_optional_string, None, None),
        (cfg.parse_optional_string, " None ", None),
        (cfg.parse_optional_string, " grid ", "grid"),
        (cfg.parse_csv_tuple, None, ()),
        (cfg.parse_csv_tuple, "a, , b", ("a", "b")),
        (cfg.parse_csv_tuple, [" b ", ""], ("b",)),
        (cfg.parse_lowering, " NEURALQX ", "neuralqx"),
        (cfg.parse_lowering, "PhysicsModel", "PhysicsModel"),
    ],
)
def test_environment_and_runtime_strings_have_the_same_meaning(parser, val, expected):
    assert parser(val) == expected


@pytest.mark.parametrize(
    "parser,val",
    [
        (cfg.parse_bool, "sometimes"),
        (cfg.parse_int, False),
        (cfg.parse_int, object()),
        (cfg.parse_float, True),
        (cfg.parse_float, object()),
        (cfg.parse_optional_string, 12),
        (cfg.parse_csv_tuple, ["valid", 3]),
        (cfg.parse_csv_tuple, 1),
        (cfg.parse_lowering, " "),
        (cfg.non_negative_int_validator, -1),
        (cfg.positive_int_validator, 0),
        (cfg.positive_float_validator, -0.5),
    ],
)
def test_invalid_options_cannot_be_interpreted_as_valid_metadata(parser, val):
    with pytest.raises(cfg.ConfigValidationError):
        parser(val)


def test_scoped_overrides_restore_global_and_local_state_after_exception(
    settings, monkeypatch
):
    s = settings
    monkeypatch.setenv("nqx_test_depth", "7")
    s.define_int(
        "DEPTH",
        default=4,
        doc="Depth bound",
        mutability=cfg.ConfigMutability.RUNTIME,
        env_default=["ABSENT_TEST_ENV", "NQX_TEST_DEPTH"],
        role="optimization",
        validator=cfg.positive_int_validator,
    )
    assert (
        s.read("DEPTH") == 7 and s.value_source("DEPTH") == cfg.ConfigSource.ENV_DEFAULT
    )
    change = []
    all_changes = []
    s.add_hook("DEPTH", change.append, run_immediately=True)
    s.add_global_hook(all_changes.append)
    s.DEPTH = 5
    initial = s.fingerprint()
    with s.patch({"DEPTH": 6}):
        with s.patch("DEPTH", 8, thread_local=True):
            with pytest.raises(RuntimeError, match="cancel"):
                with s.patch(DEPTH=9, thread_local=True):
                    assert s.DEPTH == 9 and s.get("DEPTH", thread_local=False) == 6
                    assert s.user_overrides(thread_local=True)["DEPTH"] == 9
                    assert s.value_source("DEPTH") == cfg.ConfigSource.THREAD_LOCAL
                    assert s.fingerprint(thread_local=True) != s.fingerprint()
                    raise RuntimeError("cancel")
            assert s.DEPTH == 8
        assert s.DEPTH == 6
    assert s.values["DEPTH"] == 5 and s.fingerprint() == initial
    assert s.user_overrides()["DEPTH"] == 5
    s.clear_override("DEPTH")
    assert s.DEPTH == 7 and change[-1].new_value == 7 and all_changes[-1] == change[-1]
    assert change[0].old_value == change[0].new_value == 7
    assert "DEPTH" in s.options_by_role()["optimization"]
    assert "DEPTH" in s.options_by_mutability()[cfg.ConfigMutability.RUNTIME]
    assert s.describe_option("DEPTH")["runtime_mutable"]


@pytest.mark.parametrize("flag", [True, False])
def test_forced_startup_and_immutable_options_protect_compiler_state(
    settings, monkeypatch, flag
):
    s = settings
    monkeypatch.setenv("NQX_OPERATOR_FORCE", str(flag))
    s.define_bool(
        "FORCED", default=not flag, doc="Fixed", env_force="NQX_OPERATOR_FORCE"
    )
    assert s.FORCED is flag and s.value_source("FORCED") == cfg.ConfigSource.ENV_FORCE
    assert not s.is_runtime_mutable("FORCED")
    with pytest.raises(cfg.ConfigError, match="forced"):
        s.set("FORCED", not flag)
    s.define_optional_int("CAP", default=None, doc="Capacity")
    s.define_float(
        "LENGTH",
        default=2,
        validator=cfg.positive_float_validator,
        doc="Length",
        mutability=cfg.ConfigMutability.IMMUTABLE,
    )
    s.lock_runtime()
    assert s.runtime_locked
    with pytest.raises(cfg.ConfigError, match="locked"):
        s.CAP = 2
    with pytest.raises(cfg.ConfigError, match="immutable"):
        s.LENGTH = 3
    with pytest.raises(cfg.ConfigError):
        s.set("CAP", 3, thread_local=True)
    s.unlock_runtime_for_testing()
    s.update("CAP", "3")
    assert s.CAP == 3 and s.value_source("CAP") == cfg.ConfigSource.USER


@pytest.mark.parametrize(
    "case_sensitive,valid,invalid",
    [(True, "Grid", "grid"), (False, " GRID ", "unknown")],
)
def test_custom_lowering_option_validation_preserves_previous_selection(
    settings, case_sensitive, valid, invalid
):
    s = settings
    s.define_enum(
        "MODE",
        values=("Grid", "Dense"),
        default="Grid",
        doc="Lowering mode",
        case_sensitive=case_sensitive,
    )
    s.MODE = valid
    expected = "Grid" if case_sensitive else "grid"
    assert s.MODE == expected
    for bad in [invalid, 2]:
        with pytest.raises(cfg.ConfigValidationError):
            s.MODE = bad
        assert s.MODE == expected
    with pytest.raises(cfg.ConfigError):
        s.define_string("MODE", default="other", doc="Duplicate")
    with pytest.raises(cfg.ConfigValidationError):
        s.define_option("WRONG", default="x", doc="Typed", value_type=int)
    with pytest.raises(cfg.ConfigValidationError):
        s.define_int("WRONG", default=2, doc="Bad environment", env_default=[5])


def test_inspection_is_read_only_and_nonsemantic_options_do_not_change_fingerprint(
    settings, capsys
):
    s = settings
    s.define_optional_string(
        "OUT", default=None, doc="Output directory", include_in_fingerprint=False
    )
    initial = s.fingerprint()
    s.OUT = "long directory name"
    assert s.OUT == "long directory name" and s.fingerprint() == initial
    assert s.describe_option("OUT")["effective_value"] == s.OUT
    for width in (2, 6, 80):
        report = io.StringIO()
        text = s.show(file=report, include_env=True, max_cell_width=width)
        assert text in report.getvalue() and "OUT" in text and "env_force" in text
    assert s.show(include_current=False) in capsys.readouterr().out
    assert s.get_static("Cache Directory") == s.statics["Cache Directory"]
    with pytest.raises(KeyError):
        s.get_static("UNKNOWN")
    with pytest.raises(TypeError):
        s.statics["Cache Directory"] = "x"
    with pytest.raises(TypeError):
        del s.statics["Cache Directory"]
    with pytest.raises(AttributeError):
        s.missing = 123
    with pytest.raises(AttributeError):
        _ = s.missing
    assert "ConfigManager" in repr(s)


@pytest.mark.parametrize(
    "args,kwargs",
    [
        ((None, 1), {}),
        (({}, 1), {}),
        (("EXPERIMENTAL",), {}),
        (({},), {"X": 2}),
        (("EXPERIMENTAL", True), {"X": True}),
    ],
)
def test_ambiguous_scoped_updates_fail_without_changing_options(settings, args, kwargs):
    before = settings.snapshot()
    with pytest.raises(TypeError), settings.patch(*args, **kwargs):
        pytest.fail("invalid update entered its context")
    assert before == settings.snapshot()


def test_registration_canonicalizes_defaults_and_preserves_every_precedence_level(
    settings, monkeypatch
):
    s = settings
    with pytest.raises(cfg.ConfigValidationError):
        s.register_option(cfg.ConfigOption("", 1, "empty key"))
    s.register_option(
        cfg.ConfigOption(
            "NUMBER", "2", "compile bound", parser=cfg.parse_int, value_type=int
        )
    )
    assert s.NUMBER == 2 and isinstance(s.NUMBER, int)
    assert s.value_source("NUMBER", thread_local=False) == cfg.ConfigSource.DEFAULT
    s.NUMBER = 4
    with s.patch(NUMBER=5):
        assert s.value_source("NUMBER", thread_local=False) == cfg.ConfigSource.USER
    s.clear_override("NUMBER", thread_local=True)
    assert s.NUMBER == 4
    monkeypatch.setenv(s.PREFIX + "SAMPLE_LIMIT", "7")
    s.define_int(
        "SAMPLE_LIMIT",
        default=3,
        doc="sample size",
        env_default=[s.PREFIX + "SAMPLE_LIMIT"],
    )
    assert (
        s.value_source("SAMPLE_LIMIT", thread_local=False)
        == cfg.ConfigSource.ENV_DEFAULT
    )
    assert s.SAMPLE_LIMIT == 7


def test_unused_environment_warning_names_the_unrecognized_compiler_option(
    settings, monkeypatch, capsys
):
    s = settings
    monkeypatch.setenv(s.PREFIX + "QUIETTYPO", "1")
    s._warn_unused()
    message = capsys.readouterr().out
    assert s.PREFIX + "QUIETTYPO" in message and "ignored" in message
    monkeypatch.delenv(s.PREFIX + "QUIETTYPO")
    s._warn_unused()
    assert not capsys.readouterr().out


@pytest.mark.parametrize("value", [None, 2, 1.5])
def test_unrecognized_boolean_values_cannot_silently_change_a_compilation(value):
    with pytest.raises(cfg.ConfigValidationError):
        cfg.parse_bool(value)
