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


"""Driver histories retain observation steps, numerical values, and callback context."""

import json

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.utils.io.logging import CallableLogger
from neuralqx.utils.io.logging import HistorySeries
from neuralqx.utils.io.logging import LoggerList
from neuralqx.utils.io.logging import RuntimeLogger
from neuralqx.utils.io.logging import as_logger
from neuralqx.utils.io.logging.values import normalize_log_value
from neuralqx.utils.stats import statistics


def test_sparse_nested_history_and_json_preserve_observation_coordinates(tmp_path):
    log = RuntimeLogger(every=2)
    for step in (0, 1, 2, 4):
        item = {
            "energy": statistics(jnp.array([step + 1j, step + 2 + 3j])),
            3: np.int8(step),
        }
        if step != 2:
            item["amplitudes"] = jnp.array([step + 0.5j, 1 - 1j])
        log(step, item)
    means = log.series(("energy", "Mean"))
    np.testing.assert_array_equal(means.as_arrays()[0], [0, 2, 4])
    np.testing.assert_allclose(means.values, [1 + 2j, 3 + 2j, 5 + 2j])
    assert log.flatten()["energy", "Mean"] is means
    assert log.series("energy/Mean").last == 5 + 2j
    assert list(log["3"]) == [0, 2, 4] and log.last_step == 4
    assert len(means) == 3 and "n=3" in repr(means) and "energy/Mean" in repr(log)
    out = log.save_json(tmp_path / "nested" / "history")
    data = json.loads(out.read_text())
    assert json.dumps(data, sort_keys=True) == json.dumps(log.to_dict(), sort_keys=True)
    assert data["amplitudes"] == {
        "iters": [0, 4],
        "value": [
            {"real": [0, 1], "imag": [0.5, -1]},
            {"real": [4, 1], "imag": [0.5, -1]},
        ],
    }
    log.clear()
    assert log.last_step is None and not log.data
    with pytest.raises(IndexError):
        _ = HistorySeries().last
    with pytest.raises(ValueError):
        RuntimeLogger(every=0)


@pytest.mark.parametrize("direction", [True, False])
def test_history_rejects_reusing_a_leaf_as_a_namespace(direction):
    log = RuntimeLogger()
    a, b = ({"v": 1}, {"v": {"child": 2}})
    log(1, a if direction else b)
    with pytest.raises(TypeError):
        log(2, b if direction else a)


def test_device_values_and_user_scalars_are_normalized_recursively():
    class ArrayLike:
        def tolist(self):
            return [np.int32(2), jnp.asarray(3)]

    class Opaque:
        def tolist(self):
            raise TypeError

    scalar = Opaque()
    assert normalize_log_value(scalar) is scalar
    values = (ArrayLike(), {2: np.array(4)}, [True, None, "name", b"name"])
    assert normalize_log_value(values) == (
        [2, 3],
        {"2": 4},
        [True, None, "name", b"name"],
    )
    log = RuntimeLogger()
    log(1, {"tuple": (np.complex64(0.5 + 2j), np.array([1.0, 2.0])), "rows": [tuple()]})
    assert log.to_dict()["tuple"]["value"] == [[{"real": 0.5, "imag": 2}, [1, 2]]]


@pytest.mark.parametrize(
    "selection,labels",
    [
        (None, ["energy/Mean.real", "energy/Mean.imag", "energy/count"]),
        ("energy", ["energy/Mean.real", "energy/Mean.imag"]),
        (("energy", "count"), ["energy/count"]),
        (["energy/count", "tag"], ["energy/count"]),
        ("tag", []),
    ],
)
def test_plots_show_recorded_step_and_complex_components(
    selection, labels, monkeypatch
):
    from matplotlib import pyplot as plt

    log = RuntimeLogger()
    for step in (3, 9):
        log(step, {"energy": {"Mean": step - 2j, "count": step + 2}, "tag": "obs"})
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(True))
    fig, ax = log.plot(selection, title="Energy", show=True)
    try:
        assert (
            shown == [True] and ax.get_xlabel() == "step" and ax.get_title() == "Energy"
        )
        assert [line.get_label() for line in ax.lines] == labels
        for line in ax.lines:
            np.testing.assert_array_equal(line.get_xdata(), [3, 9])
            ref = {
                "energy/Mean.real": [3, 9],
                "energy/Mean.imag": [-2, -2],
                "energy/count": [5, 11],
            }
            np.testing.assert_array_equal(line.get_ydata(), ref[line.get_label()])
        assert log.plot("energy", field=None, ax=ax)[0] is fig
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "style",
    [
        "two",
        "state",
        "third_driver",
        "positional_driver",
        "four_positional",
        "keyword",
        "variadic",
    ],
)
def test_callable_loggers_receive_exact_state_and_driver_by_signature(style):
    calls = []

    def two(step, item):
        calls.append((step, item))

    def state(step, item, state):
        calls.append((step, item, state))

    def third_driver(step, item, driver=None):
        calls.append((step, item, driver))

    def positional_driver(step, item, driver, /):
        calls.append((step, item, driver))

    def four_positional(step, item, state, driver, /):
        calls.append((step, item, state, driver))

    def keyword(step, item, state, *, driver):
        calls.append((step, item, state, driver))

    def variadic(*args, **kwargs):
        calls.append((*args, kwargs["driver"]))

    callback = locals()[style]
    item = {"energy": 3}
    vstate, driver = object(), object()
    CallableLogger(callback)(4, item, vstate, driver=driver)
    extra = {
        "two": (),
        "state": (vstate,),
        "third_driver": (driver,),
        "positional_driver": (driver,),
    }.get(style, (vstate, driver))
    assert calls == [(4, item, *extra)]


def test_loggers_fan_out_flush_and_support_process_policies(tmp_path, monkeypatch):
    import jax

    a, b = RuntimeLogger(), RuntimeLogger(log_on_all_processes=True)
    events = []

    def hook(step, item):
        events.append((step, item))

    group = as_logger([a, None, [b, hook], False])
    monkeypatch.setattr(jax, "process_index", lambda: 1)
    group(1, {"e": 12})
    assert not events and a.last_step is None and b.last_step == 1
    assert not a.save_json(tmp_path / "primary.json").exists()
    assert b.save_json(tmp_path / "rank.json").exists()
    for key, logger in enumerate((a, b)):
        monkeypatch.setattr(
            logger, "flush", lambda *a, which=key, **kw: events.append((which, a, kw))
        )
    group.flush("state", driver="driver")
    assert events == [
        (0, ("state",), {"driver": "driver"}),
        (1, ("state",), {"driver": "driver"}),
    ]
    assert (
        isinstance(as_logger(True), RuntimeLogger)
        and as_logger(a) is a
        and not LoggerList([])
    )
    assert as_logger([None, False]) is None
    for invalid in ("text", b"bytes", {}, 12):
        with pytest.raises(TypeError):
            as_logger(invalid)


def test_observations_do_not_alias_a_reused_numpy_buffer(tmp_path):
    log = RuntimeLogger()
    buffer = np.array([3 + 2j, -4j])
    log(0, {"correlation": buffer})
    buffer[:] *= 2
    log(1, {"correlation": buffer})
    buffer[:] = 0
    np.testing.assert_array_equal(
        log["correlation"].values, [[3 + 2j, -4j], [6 + 4j, -8j]]
    )
    assert json.loads(log.save_json(tmp_path / "c.json").read_text())["correlation"][
        "value"
    ][1]["real"] == [6, 0]


def test_nested_default_field_and_object_histories_retain_numeric_observations():
    from decimal import Decimal

    from matplotlib import pyplot as plt

    log = RuntimeLogger()
    for step in (1, 4):
        log(
            step, {"energy": {"Mean": {"value": Decimal(step) / 4}, "opaque": object()}}
        )
    fig, axis = log.plot("energy")
    try:
        traces = {line.get_label(): line for line in axis.lines}
        assert set(traces) == {"energy/Mean/value.real", "energy/Mean/value.imag"}
        np.testing.assert_array_equal(
            traces["energy/Mean/value.real"].get_xdata(), [1, 4]
        )
        np.testing.assert_allclose(
            traces["energy/Mean/value.real"].get_ydata(), [0.25, 1.0]
        )
        np.testing.assert_array_equal(
            traces["energy/Mean/value.imag"].get_ydata(), [0, 0]
        )
    finally:
        plt.close(fig)
