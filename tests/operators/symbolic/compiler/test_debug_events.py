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


"""Compiler tracing preserves numerical results, exceptions and nested scopes."""

import logging

import numpy as np
import pytest

from neuralqx.operator.symbolic import config
from neuralqx.operator.symbolic import debug


@pytest.fixture
def trace_log(tmp_path):
    with config.patch(
        DEBUG_LOG_DIR=str(tmp_path),
        DEBUG_LOG_TO_FILE=True,
        DEBUG_VERBOSITY="debug",
        DEBUG_SCOPES="all",
        DEBUG_PASSES="",
        DEBUG=True,
    ):
        debug.refresh_settings(reinit=True)
        path = debug.get_logfile()
        assert path is not None and path.is_file()
        yield path
    debug.refresh_settings(reinit=True)


@pytest.mark.parametrize(
    "decorator,needle",
    [(debug.trace, "CALL"), (debug.timeit, "TIME"), (debug.io_trace, "OUT")],
)
def test_tracing_reports_arrays_without_changing_user_results(
    trace_log, decorator, needle
):
    def contract(x, *, scale=1):
        return x * scale

    observed = decorator(contract)
    x = np.arange(6).reshape(2, 3)
    np.testing.assert_array_equal(observed(x, scale=3), 3 * x)
    assert observed.__name__ == "contract"
    log = trace_log.read_text()
    assert needle in log and "contract" in log
    if decorator is not debug.timeit:
        assert "shape=(2, 3)" in log


@pytest.mark.parametrize("decorator", [debug.trace, debug.errors_only])
@pytest.mark.parametrize("reraise", [False, True])
def test_tracing_retains_the_original_exception_and_restores_context(
    trace_log, decorator, reraise
):
    class Fault(ValueError):
        pass

    @decorator(tag="physics", reraise=reraise)
    def invalid():
        raise Fault("invalid quantum label")

    if reraise:
        with pytest.raises(Fault, match="quantum label"):
            invalid()
    else:
        assert invalid() is None
    with debug.tagged("next"):
        debug.event("following operation")
    lines = trace_log.read_text().splitlines()
    assert any("invalid quantum label" in line for line in lines)
    assert "depth=0" in next(line for line in lines if "following operation" in line)


def test_scoped_events_filter_passes_summarize_fields_and_retain_recent_history(
    trace_log,
):
    with config.patch(DEBUG_SCOPES="compile,pass:factor", DEBUG_PASSES="factor"):
        path = debug.get_logfile()
        start = debug.recent_event_count()
        debug.event(
            "visible message",
            scope="passes",
            pass_name="factor",
            payload={
                "index": np.array([3]),
                "settings": list(range(15)),
                "phase": None,
            },
        )
        debug.event("hidden message", scope="passes", pass_name="other")
        debug.event("unknown scope", scope="ir")
        assert debug.recent_event_count() == start + 1
        debug.log_once(logging.WARNING, str(path), "record once", tag="guard")
        debug.log_once(logging.WARNING, str(path), "repeated marker", tag="guard")
        text = path.read_text()
        assert "visible message" in text and "shape=(1,)" in text and "settings" in text
        assert "hidden message" not in text and "unknown scope" not in text
        assert text.count("record once") == 1 and "repeated marker" not in text
        debug.dump_recent_events(n=2, tag="history")
        assert "End recent events" in path.read_text()


def test_debug_wrappers_are_transparent_when_disabled():
    with config.patch(DEBUG=False):
        for decorate in (debug.trace, debug.errors_only, debug.timeit, debug.io_trace):
            wrapped = decorate(lambda x: x + 1)
            assert wrapped(5) == 6
            with pytest.raises(TypeError):
                wrapped(None)
        before = debug.recent_event_count()
        debug.dump_recent_events()
        assert debug.recent_event_count() == before


def test_nested_traces_report_slow_calls_and_nested_depth(trace_log):
    @debug.timeit(warn_ms=0)
    @debug.trace(warn_slow_ms=0)
    def inner():
        return 2

    @debug.trace
    def outer():
        return inner() + 1

    assert outer() == 3
    text = trace_log.read_text()
    assert "depth=2" in text and "SLOW" in text and "inner" in text


@pytest.mark.parametrize(
    "scopes,passes,query,pass_name,expected",
    [
        ("all", "", "pipeline", "fusion", True),
        ("all", "fusion", "pipeline", None, True),
        ("all", "fusion", "pipeline", "FUSION", True),
        ("all", "fusion", "passes", "lower", False),
        ("all", "fusion", "compiler", None, True),
        ("pass:fusion", "", "passes", "fusion", True),
        ("pass:fusion", "", "lower", None, False),
    ],
)
def test_scope_aliases_and_named_pass_filters_select_the_requested_trace(
    trace_log, scopes, passes, query, pass_name, expected
):
    with config.patch(DEBUG_SCOPES=scopes, DEBUG_PASSES=passes):
        debug.refresh_settings()
        assert debug.is_scope_enabled(query, pass_name=pass_name) is expected
        assert debug.initialise() == debug.get_logfile()


@pytest.mark.parametrize(
    "decorator", [debug.trace, debug.timeit, debug.io_trace, debug.errors_only]
)
def test_critical_verbosity_hides_intermediate_records_and_preserves_exceptions(
    trace_log, decorator
):
    with config.patch(DEBUG_VERBOSITY="critical"):
        path = debug.get_logfile()

        @decorator
        def read(x):
            if x is None:
                raise ValueError("unreadable element")
            return x

        assert read(4) == 4
        with pytest.raises(ValueError, match="unreadable element"):
            read(None)
        assert "unreadable element" not in path.read_text()


def test_session_summary_counts_successful_and_failed_scientific_evaluations(
    trace_log, monkeypatch
):
    from collections import Counter

    for name in ("_STATS_CALLS", "_STATS_ERRORS", "_STATS_TOTAL_NS", "_STATS_MAX_NS"):
        monkeypatch.setattr(debug, name, Counter())
    debug._atexit_summary()
    assert "Debug summary" not in trace_log.read_text()

    @debug.trace
    def normalization(x):
        return 1 / x

    assert normalization(2) == 0.5
    debug._atexit_summary()
    assert "Top errors" not in trace_log.read_text()
    with pytest.raises(ZeroDivisionError):
        normalization(0)
    debug._atexit_summary()
    text = trace_log.read_text()
    assert "normalization calls=2" in text and "normalization errors=1" in text


@pytest.mark.parametrize(
    "value,default,result",
    [
        (None, True, True),
        ("yes", False, True),
        ("OFF", True, False),
        ("unset", True, True),
    ],
)
def test_legacy_debug_boolean_inputs_have_stable_defaults(value, default, result):
    assert debug._parse_bool(value, default) == result


def test_debug_record_fragmentation_retains_every_traceback_line():
    text = "first\nsecond\nthird"
    parts = list(debug._split_lines(text, 8))
    assert parts == ["first", "second", "third"]
    assert list(debug._split_lines("", 8)) == []
    assert list(debug._split_lines(text, 100)) == [text]


def test_setting_reader_accepts_untyped_config_providers(tmp_path, monkeypatch):
    class Config(dict):
        get_static = dict.get

    cfg = Config(
        DEBUG="On",
        DEBUG_VERBOSITY=30,
        DEBUG_SCOPES=["compiler", "pass:", "pass:lowering"],
        DEBUG_PASSES=None,
        DEBUG_LOG_DIR=str(tmp_path),
        DEBUG_LOG_TO_FILE="off",
    )
    monkeypatch.setattr(debug, "_get_cfg", lambda: cfg)
    state = debug.read_settings()
    assert state.enabled and state.verbosity == logging.WARNING
    assert state.scopes == ("compile", "pass:", "pass:lowering")
    assert state.pass_filter == ("lowering",) and state.logfile is None
    cfg.update(DEBUG=False, DEBUG_SCOPES=None, DEBUG_VERBOSITY=None, DEBUG_PASSES=42)
    state = debug.read_settings()
    assert (
        state.scopes == ("all",)
        and state.verbosity == logging.INFO
        and state.pass_filter == ("42",)
    )


def test_device_array_summary_records_placement_without_dumping_values(trace_log):
    import jax.numpy as jnp

    arr = jnp.arange(19)

    class Payload:
        def __repr__(self):
            return "custom physics input"

    @debug.io_trace
    def passthrough(x, meta):
        return x

    np.testing.assert_array_equal(passthrough(arr, Payload()), arr)
    text = trace_log.read_text()
    assert (
        "shape=(19,)" in text and "device=" in text and "custom physics input" in text
    )
