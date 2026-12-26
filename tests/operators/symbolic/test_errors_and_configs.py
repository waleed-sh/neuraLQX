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

# Copyright (c) 2026 The neuraLQX and nkDSL Authors - All rights reserved.


from __future__ import annotations

import logging

import pytest

from neuralqx.operator import symbolic as nkdsl
from neuralqx.operator.symbolic.configs import UnknownOptionError
from neuralqx.operator.symbolic.errors import SymbolicCompilerError
from neuralqx.operator.symbolic.errors import SymbolicError
from neuralqx.operator.symbolic.errors import SymbolicOperatorExecutionError
from neuralqx.utils.errors import neuralqxError


def test_custom_error_messages_are_descriptive():
    err = SymbolicError("Primary", hint="Do X", details="Context Y")
    message = str(err)
    assert "Primary" in message
    assert "Hint: Do X" in message
    assert "Details: Context Y" in message

    exec_err = SymbolicOperatorExecutionError()
    assert "compile" in str(exec_err).lower()

    comp_err = SymbolicCompilerError()
    text = str(comp_err)
    assert "Symbolic compilation failed" in text
    assert "Check the symbolic IR" in text


@pytest.mark.parametrize(
    "error_type",
    [
        nkdsl.SymbolicError,
        nkdsl.SymbolicOperatorError,
        nkdsl.SymbolicOperatorExecutionError,
        nkdsl.SymbolicCompilationError,
        nkdsl.SymbolicCompilerError,
        nkdsl.SymbolicDiagnosticsError,
        nkdsl.ConfigError,
        nkdsl.UnknownOptionError,
        nkdsl.ConfigValidationError,
    ],
)
def test_symbolic_failures_are_caught_by_the_package_error_base(error_type):
    with pytest.raises(neuralqxError, match="failure") as caught:
        raise error_type("failure")
    assert isinstance(caught.value, nkdsl.SymbolicError)
    assert error_type.__module__.startswith("neuralqx.operator.symbolic.errors")


@pytest.mark.parametrize(
    ("operation", "category"),
    [
        (
            lambda: nkdsl.SymbolicCompilerOptions(backend_preference="unsupported"),
            ValueError,
        ),
        (lambda: nkdsl.AmplitudeExpr(op="unknown", args=()), ValueError),
        (lambda: nkdsl.symbol(""), ValueError),
        (lambda: nkdsl.coerce_amplitude_expr(object()), TypeError),
        (lambda: nkdsl.LOWERING_REGISTRY.resolve("missing"), KeyError),
    ],
)
def test_validation_keeps_builtin_category_and_package_error_base(operation, category):
    with pytest.raises(category) as caught:
        operation()
    assert isinstance(caught.value, neuralqxError)


def test_configuration_failures_use_local_symbolic_types():
    from neuralqx.operator.symbolic import configs

    assert configs.ConfigError is nkdsl.ConfigError
    assert configs.ConfigValidationError is nkdsl.ConfigValidationError
    assert configs.UnknownOptionError is nkdsl.UnknownOptionError
    with pytest.raises(neuralqxError) as caught:
        nkdsl.config.get("MISSING_SYMBOLIC_OPTION")
    assert isinstance(caught.value, nkdsl.UnknownOptionError)
    with pytest.raises(neuralqxError) as caught:
        nkdsl.config.LOWERING = ""
    assert isinstance(caught.value, nkdsl.ConfigValidationError)


def test_legacy_error_and_warning_aliases_are_not_exported():
    from neuralqx.operator.symbolic import errors
    from neuralqx.operator.symbolic import warnings

    assert not hasattr(nkdsl, "NKDSLError")
    assert not hasattr(errors, "NKDSLError")
    assert not hasattr(nkdsl, "NKDSLWarning")
    assert not hasattr(warnings, "NKDSLWarning")


def test_config_has_expected_debug_options_and_patch_semantics():
    opts = set(nkdsl.cfg.list_options())
    required = {
        "EXPERIMENTAL",
        "DEBUG",
        "DEBUG_VERBOSITY",
        "DEBUG_SCOPES",
        "DEBUG_PASSES",
        "DEBUG_LOG_TO_FILE",
        "DEBUG_LOG_DIR",
    }
    assert required.issubset(opts)

    old_debug = nkdsl.cfg.get("DEBUG")
    with nkdsl.cfg.patch(
        DEBUG=True,
        DEBUG_VERBOSITY="debug",
        DEBUG_SCOPES="compile,passes",
        DEBUG_PASSES="symbolic_validation",
        DEBUG_LOG_TO_FILE=False,
    ):
        assert nkdsl.cfg.get("DEBUG") is True
        assert nkdsl.cfg.get("DEBUG_VERBOSITY") == "debug"
        assert nkdsl.cfg.get("DEBUG_SCOPES") == ("compile", "passes")
        assert nkdsl.cfg.get("DEBUG_PASSES") == ("symbolic_validation",)
        assert nkdsl.cfg.get("DEBUG_LOG_TO_FILE") is False

    assert nkdsl.cfg.get("DEBUG") == old_debug


def test_config_unknown_option_and_thread_local_override():
    with pytest.raises(UnknownOptionError):
        nkdsl.cfg.get("DOES_NOT_EXIST")

    original = nkdsl.cfg.get("EXPERIMENTAL")
    with nkdsl.cfg.thread_local_override("EXPERIMENTAL", not original):
        assert nkdsl.cfg.get("EXPERIMENTAL") == (not original)
    assert nkdsl.cfg.get("EXPERIMENTAL") == original


def test_debug_settings_refresh_and_scope_filters():
    import neuralqx.operator.symbolic.debug as nkdebug

    with nkdsl.cfg.patch(
        DEBUG=True,
        DEBUG_SCOPES="compile,passes",
        DEBUG_PASSES="symbolic_validation",
        DEBUG_LOG_TO_FILE=False,
    ):
        nkdebug.refresh_settings(reinit=True)
        assert nkdebug.is_enabled()
        assert nkdebug.is_scope_enabled("compile")
        assert not nkdebug.is_scope_enabled("ir")
        assert nkdebug.is_scope_enabled("passes", pass_name="symbolic_validation")
        assert not nkdebug.is_scope_enabled(
            "passes", pass_name="symbolic_normalization"
        )

    nkdebug.refresh_settings(reinit=True)


def test_debug_false_disables_all_debug_emission(tmp_path):
    import neuralqx.operator.symbolic.debug as nkdebug

    before_len = nkdebug.recent_event_count()

    with nkdsl.cfg.patch(
        DEBUG=False,
        DEBUG_VERBOSITY="debug",
        DEBUG_SCOPES="all,passes",
        DEBUG_PASSES="symbolic_validation",
        DEBUG_LOG_TO_FILE=True,
        DEBUG_LOG_DIR=str(tmp_path),
    ):
        nkdebug.refresh_settings(reinit=True)
        assert nkdebug.is_enabled() is False
        assert nkdebug.get_logfile() is None

        nkdebug.event(
            "debug should be silent",
            scope="compile",
            level=logging.DEBUG,
            step="test",
        )

    assert nkdebug.recent_event_count() == before_len
    assert not any(tmp_path.iterdir())
