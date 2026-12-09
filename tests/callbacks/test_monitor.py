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


"""Live monitoring snapshots, final delivery, output files and callback throttling."""

import csv
import io
import json
from types import SimpleNamespace
from urllib.error import HTTPError
from urllib.request import Request
from urllib.request import urlopen

import numpy as np
import pytest

from neuralqx import callbacks as cb
from neuralqx.callbacks import live_monitoring as live
from neuralqx.callbacks.progress import _progress_should_refresh_postfix


def request(monitor, path, *, post=False, headers=None):
    req = Request(monitor.url + path, data=b"" if post else None, headers=headers or {})
    with urlopen(req, timeout=4) as response:
        return response.headers, response.read()


@pytest.mark.installed_wheel
def test_retention_incremental_cursors_final_delivery_and_csv_round_trip():
    with cb.LiveMonitor(
        port=0, max_points=2, objective_label="Energy", update_interval_ms=50
    ) as m:
        assert m.is_running
        for path, mime in [
            ("/", "text/html"),
            ("/monitor.css", "text/css"),
            ("/monitor.js", "text/javascript"),
        ]:
            h, data = request(m, path)
            assert h.get_content_type() == mime and len(data) > 100
        m.log(
            4, {"Energy": (-2 + 0.1j, 0.04), "local": np.array([1, 2]), "wallclock": 3}
        )
        m.log(
            5,
            (0.5, 0.1),
            {"mag,net": {"Mean": 3, "Sigma": 0.2}},
            diagnostics={"accept": 0.75},
        )
        m.log(
            6, log_data={"Loss": float("nan"), "other": True}, event_label="validation"
        )
        m.begin_validation()
        assert m.snapshot()["status"] == "validating"
        m.finish(wait=True)
        snapshot = json.loads(request(m, "/api/updates?after=0")[1])
        assert (
            snapshot["reset"]
            and snapshot["cursor"] == 3
            and snapshot["status"] == "completed"
        )
        assert [r["step"] for r in snapshot["rows"]] == [5, 6]
        assert snapshot["rows"][0]["metrics"]["mag,net"] == [3, 0.2]
        assert snapshot["rows"][1]["metrics"]["__objective__"] == [None, None]
        assert snapshot["rows"][0]["diagnostics"] == {"accept": 0.75}
        assert m.snapshot(2)["rows"] == snapshot["rows"][1:]
        assert m.snapshot(3)["rows"] == [] and m.snapshot(20)["reset"]
        rows = list(csv.DictReader(io.StringIO(request(m, "/history.csv")[1].decode())))
        assert [r["step"] for r in rows] == ["5", "6"] and rows[0][
            "mag,net error"
        ] == "0.2"
        assert rows[1]["event"] == "validation" and rows[1]["Energy"] == ""
        m.log(9, 12)
        m.finish("failed", wait=True)
        assert m.snapshot()["cursor"] == 3 and m.snapshot()["status"] == "completed"
    m.shutdown()
    assert not m.is_running


def test_public_stop_and_read_only_validation_use_monitor_state():
    with cb.LiveMonitor(port=0) as m:
        for path in ("/absent", "/api/updates?after=bad"):
            with pytest.raises(HTTPError) as err:
                request(m, path)
            with err.value:
                assert err.value.code in (400, 404)
        with pytest.raises(HTTPError) as err:
            request(m, "/api/stop", post=True)
        with err.value:
            assert err.value.code == 403 and not m.abort_requested
        h = {"X-Monitor-Token": m.snapshot()["token"], "Origin": m.url}
        assert json.loads(request(m, "/api/stop", post=True, headers=h)[1]) == {
            "ok": True
        }
        m.begin_validation()
        assert m.abort_requested and m.snapshot()["status"] == "stopping"
        m.finish("stopped", wait=True)
        assert m.snapshot()["status"] == "stopped"
    with cb.LiveMonitor(port=0) as m:
        m.begin_validation()
        request(
            m,
            "/api/stop",
            post=True,
            headers={"X-Monitor-Token": m.snapshot()["token"]},
        )
        assert not m.abort_requested


@pytest.mark.parametrize(
    "settings",
    [
        {"port": -1},
        {"port": 65536},
        {"queue_size": 0},
        {"max_points": 1},
        {"update_interval_ms": 49},
    ],
)
def test_illegal_monitor_settings_fail_before_opening_a_server(settings):
    with pytest.raises(ValueError):
        cb.LiveMonitor(**settings)


@pytest.mark.parametrize("outcome", ["completed", "failed", "stopped"])
def test_callback_flushes_throttled_final_step_and_can_restart(outcome):
    c = cb.CallbackContext(
        SimpleNamespace(
            loss_stats=SimpleNamespace(
                mean=2.0, error_of_mean=0.3, variance=4.0, r_hat=1.1
            ),
            loss_name="E",
        ),
        0,
        {"acceptance": 0.7, "X": 1},
    )
    with cb.LiveMonitoringCallback(port=0, every=2, min_interval=1e5) as callback:
        callback.run_started(c)
        m = callback.monitor
        callback.step_finished(c)
        c.step = 1
        callback.step_finished(c)
        if outcome == "failed":
            callback.run_failed(c)
        if outcome == "stopped":
            request(
                m,
                "/api/stop",
                post=True,
                headers={"X-Monitor-Token": m.snapshot()["token"]},
            )
            assert callback.step_started(c).stop
        callback.run_finished(c)
        m.finish(wait=True)
        data = m.snapshot()
        assert data["status"] == outcome and [r["step"] for r in data["rows"]] == [0, 1]
        assert data["rows"][1]["diagnostics"] == {
            "acceptance": 0.7,
            "variance": 4.0,
            "r_hat": 1.1,
        }
        callback.run_started(c)
        assert not m.is_running and callback.monitor.snapshot()["cursor"] == 0


def test_unavailable_monitor_and_invalid_cadence_preserve_training(monkeypatch):
    for kw in ({"every": 0}, {"min_interval": -1}, {"min_interval": np.inf}):
        with pytest.raises(ValueError):
            cb.LiveMonitoringCallback(**kw)

    def unavailable(*a, **kw):
        raise OSError("no port")

    monkeypatch.setattr(live, "LiveMonitor", unavailable)
    with (
        cb.LiveMonitoringCallback() as hook,
        pytest.warns(RuntimeWarning, match="no port"),
    ):
        c = cb.CallbackContext(SimpleNamespace(loss_name="E"), 2, {})
        hook.run_started(c)
        assert hook.step_started(c) is None
        hook.step_finished(c)
        hook.run_finished(c)


def test_progress_refreshes_final_value_and_closes_after_failure(monkeypatch):
    import tqdm.auto

    class Bar:
        def __init__(self, **kw):
            self.__dict__.update(kw)
            self.n = 0
            self.labels = []
            self.closed = 0

        def set_postfix_str(self, s, **kw):
            self.labels.append(s)

        def update(self, n):
            self.n += n

        def close(self):
            self.closed += 1

    monkeypatch.setattr(tqdm.auto, "tqdm", Bar)
    with pytest.raises(ValueError):
        cb.ProgressBar(4, every=0)
    hook = cb.ProgressBar(3, every=2, min_interval=None)
    c = cb.CallbackContext(SimpleNamespace(loss_name="E", loss_stats=1), 0, {})
    hook.step_finished(c)
    hook.run_started(c)
    bar = hook._bar
    for _ in range(3):
        hook.step_finished(c)
    hook.run_failed(c)
    hook.run_finished(c)
    assert bar.labels == ["E=1", "E=1"] and bar.closed == 1 and bar.n == 3
    a = SimpleNamespace(
        n=2, total=5, _time=lambda: 4.0, last_print_t=3.0, mininterval=2.0
    )
    assert not _progress_should_refresh_postfix(a, every=2)
    a.mininterval = 0.5
    assert _progress_should_refresh_postfix(a, every=2)
