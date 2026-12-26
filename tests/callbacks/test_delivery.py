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


"""Backpressure, delivery failures and out-of-order polling of scientific metrics."""

import errno
import socket
from threading import Event
from types import SimpleNamespace

import numpy as np
import pytest

from neuralqx.callbacks import CallbackContext
from neuralqx.callbacks import LiveMonitor
from neuralqx.callbacks import LiveMonitoringCallback


def test_slow_device_scalar_cannot_block_training_and_latest_measurement_survives():
    entered, release = Event(), Event()

    class DeferredScalar:
        def __array__(self, dtype=None, copy=None):
            entered.set()
            if not release.wait(10):
                raise RuntimeError("consumer was never released")
            return np.asarray(7.0, dtype=dtype)

    with LiveMonitor(port=0, queue_size=2) as monitor:
        try:
            monitor.log(0, DeferredScalar())
            assert entered.wait(5)
            for i in range(1, 8):
                monitor.log(i, float(i))
        finally:
            release.set()
        monitor.finish(wait=True)
        page = monitor.snapshot()
        assert page["dropped"] == 5
        assert [row["step"] for row in page["rows"]] == [0, 6, 7]
        assert [row["seq"] for row in page["rows"]] == [1, 2, 3]
        assert page["rows"][0]["metrics"]["__objective__"][0] == 7.0
        assert monitor.snapshot(after=18)["reset"]


def test_malformed_optional_observation_is_isolated_and_the_run_still_finishes():
    class Broken:
        @property
        def mean(self):
            raise ArithmeticError("upstream scalar unavailable")

    class NoArray:
        def __array__(self, **kwargs):
            raise ValueError("unavailable")

    with LiveMonitor(port=0) as monitor:
        monitor.log(0, Broken())
        monitor.log(
            1,
            3.0,
            {"bad": NoArray(), "label": "unused", "potential": np.complex64(2 + 1j)},
        )
        monitor.finish(wait=True)
        page = monitor.snapshot()
        assert "ArithmeticError" in page["message"] and page["status"] == "completed"
        assert [row["step"] for row in page["rows"]] == [1]
        assert set(page["rows"][0]["metrics"]) == {"__objective__", "potential"}


def test_two_live_jobs_can_select_distinct_ports_and_close_independently():
    with socket.socket() as claimed:
        claimed.bind(("127.0.0.1", 0))
        claimed.listen()
        port = claimed.getsockname()[1]
        with LiveMonitor(port=port) as first, LiveMonitor(port=port) as second:
            assert len({port, first.port, second.port}) == 3
            first.shutdown()
            assert second.is_running
            second.log(0, 4)
            second.finish(wait=True)
            assert second.snapshot()["cursor"] == 1


@pytest.mark.parametrize(
    "error,expected_attempts",
    [(errno.EACCES, [8100]), (errno.EADDRINUSE, [65534, 65535])],
)
def test_unavailable_listener_reports_the_bind_error_and_bounds_retry(
    monkeypatch, error, expected_attempts
):
    from neuralqx.callbacks import live_monitoring

    attempts = []

    def unavailable(address, handler):
        attempts.append(address[1])
        raise OSError(error, "listener unavailable")

    monkeypatch.setattr(live_monitoring, "ThreadingHTTPServer", unavailable)
    with pytest.raises(OSError) as exc:
        LiveMonitor(port=expected_attempts[0])
    assert exc.value.errno == error and attempts == expected_attempts


@pytest.mark.parametrize("steps", [0, 1])
def test_automatic_cleanup_after_an_empty_or_completed_run(steps):
    ctx = CallbackContext(SimpleNamespace(loss_stats=2.0, loss_name="E"), 0, {})
    with LiveMonitoringCallback(port=0, close_on_finish=True) as callback:
        callback.run_started(ctx)
        monitor = callback.monitor
        with pytest.raises(ValueError, match="status"):
            monitor.finish("unknown", wait=True)
        for _ in range(steps):
            callback.step_finished(ctx)
        callback.run_finished(ctx)
        assert callback.monitor is None and not monitor.is_running
