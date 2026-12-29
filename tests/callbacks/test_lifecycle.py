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


"""Callback control, ordering and side effects through the real driver loop."""

from itertools import product
from types import SimpleNamespace

import jax.numpy as jnp
import pytest

from neuralqx import callbacks as cb
from neuralqx.callbacks.adapters import as_callback
from neuralqx.callbacks.adapters import as_tuple
from neuralqx.callbacks.control import as_control
from neuralqx.driver.base import AbstractVariationalDriver


class QuadraticDriver(AbstractVariationalDriver):
    def __init__(self):
        state = SimpleNamespace(parameters=jnp.array(2.0), reset=lambda: None)
        super().__init__(state, loss_name="Energy")

    def compute_loss_and_update(self):
        x = self.state.parameters
        return float(x * x), float(2 * x)

    def update_parameters(self, update):
        self.state.parameters -= 0.1 * update


EVENTS = (
    "run_started",
    "step_started",
    "update_started",
    "update_computed",
    "parameters_updating",
    "step_finished",
    "run_finished",
    "run_failed",
)


@pytest.mark.parametrize(
    "options, expected",
    [({}, (5, 0.1)), ({"progress_every": 1, "progress_min_interval": 0.0}, (1, 0.0))],
)
def test_driver_progress_defaults_and_overrides(monkeypatch, options, expected):
    settings = []

    def capture(bar, context):
        settings.append((bar.every, bar.min_interval))

    monkeypatch.setattr(cb.ProgressBar, "run_started", capture)
    driver = QuadraticDriver()
    driver.run(7, show_progress=True, **options)
    assert settings == [expected]
    assert driver.step_count == 7


def test_control_merge_has_a_neutral_element_and_preserves_first_reason():
    controls = [
        cb.CallbackControl.continue_(),
        cb.CallbackControl.skip_parameter_update("skip"),
        cb.CallbackControl.stop_run("stop"),
        cb.CallbackControl(stop=True, skip_update=True),
    ]
    for left, right, third in product(controls, repeat=3):
        result = left.merge(right)
        assert result.stop == (left.stop or right.stop) and result.skip_update == (
            left.skip_update or right.skip_update
        )
        assert result.reason == (left.reason or right.reason)
        assert result.merge(third) == left.merge(right.merge(third))
    for value, stop in [(True, False), (None, False), (False, True)]:
        assert as_control(value).stop is stop
    with pytest.raises(TypeError):
        as_control(0)


@pytest.mark.parametrize("event", EVENTS)
def test_hooks_are_ordered_stably_and_early_stop_short_circuits_each_event(event):
    trace = []
    ctx = cb.CallbackContext(QuadraticDriver(), 2, {})

    def hook(label, result):
        def dispatch(self, context):
            assert context is ctx
            trace.append(label)
            return result

        return dispatch

    def callback(label, priority, result):
        return type(
            "Ordered",
            (cb.Callback,),
            {"priority": priority, event: hook(label, result)},
        )()

    pipeline = cb.CallbackList(
        [
            callback("middle", 2, None),
            callback("stop", 2, cb.CallbackControl.stop_run("enough")),
        ],
        extra=[callback("last", 4, None), callback("first", -2, True)],
    )
    if event in ("run_finished", "run_failed"):
        getattr(pipeline, event)(ctx)
    else:
        with pytest.raises(cb.StopRun, match="enough"):
            getattr(pipeline, event)(ctx)
    assert trace == ["first", "middle", "stop"]
    empty = cb.CallbackPipeline()
    assert not empty and not empty.stores_history and not empty.requires_log_data
    getattr(empty, event)(ctx)
    assert getattr(cb.Callback(), event)(ctx) is None


def test_rejected_update_never_mutates_parameters_or_advances_accepted_step():
    seen = []

    class Controller(cb.Callback):
        stores_history = True

        def step_started(self, c):
            assert c.update is None and not c.accepted and c.error is None

        def update_computed(self, c):
            if not seen:
                return cb.CallbackControl.skip_parameter_update("retry")

        def step_finished(self, c):
            assert c.loss_name == "Energy" and c.log_data["Energy"] == c.loss
            seen.append((c.step, c.accepted, float(c.state.parameters), c.update))

    d = QuadraticDriver()
    records = d.run(3, callbacks=Controller())
    assert [s[:2] for s in seen] == [(0, False), (0, True), (1, True)]
    assert [s[2] for s in seen] == pytest.approx([2, 1.6, 1.28])
    assert [r["Energy"] for r in records] == pytest.approx([4, 4, 2.56])
    assert d.step_count == 2


def test_function_and_legacy_callbacks_report_the_last_accepted_result():
    trace = []
    d = QuadraticDriver()

    def legacy(step, log, driver):
        assert driver is d and log["Energy"] > 0
        trace.append(step)
        return step < 1

    d.run(
        8, callbacks=(cb.FunctionCallback(lambda c: trace.append(c.accepted)), legacy)
    )
    assert trace == [True, 0, True, 1] and d.step_count == 2
    assert as_tuple(None) == () and as_tuple(legacy) == (legacy,)
    assert as_tuple(iter([legacy])) == (legacy,)
    assert isinstance(as_callback(legacy), cb.LegacyCallbackWrapper)
    for bad in (4, "text", b"x"):
        with pytest.raises(TypeError):
            as_tuple(bad)
        with pytest.raises(TypeError):
            as_callback(bad)


def test_driver_error_reaches_failure_and_finalization_with_original_exception():
    original = ArithmeticError("observable failed")
    seen = []

    class Broken(cb.Callback):
        def parameters_updating(self, c):
            raise original

        def run_failed(self, c):
            seen.append(("failed", c.error))

        def run_finished(self, c):
            seen.append(("finished", c.error))

    d = QuadraticDriver()
    with pytest.raises(ArithmeticError) as err:
        d.run(2, callbacks=Broken())
    assert err.value is original and seen == [
        ("failed", original),
        ("finished", original),
    ]
    assert d.step_count == 0 and float(d.state.parameters) == 2


def test_legacy_object_uses_original_hook_signatures_and_reject_convention():
    d = QuadraticDriver()
    c = cb.CallbackContext(d, 3, {"observation": 1})
    base = cb.AbstractCallback()
    c.error = ArithmeticError("failed observation")
    for event in EVENTS:
        assert getattr(base, event)(c) is None

    class Reject(cb.AbstractCallback):
        @property
        def callback_order(self):
            return -15

        def on_compute_update_end(self, step, data, driver):
            assert (step, data, driver) == (3, c.log_data, d)
            return True

    p = cb.CallbackPipeline(Reject())
    assert p.stores_history and p.requires_log_data and p.update_computed(c)
    c.update = 2
    c.error = ValueError()
    c.accepted = True
    c.reset_step(step=5, log_data={})
    assert (c.update, c.error, c.accepted, c.log_data) == (None, None, False, {})
