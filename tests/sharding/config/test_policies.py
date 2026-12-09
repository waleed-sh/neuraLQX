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


"""Topology validation before JAX connects processes or discovers local devices."""

import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.config import ConfigError
from neuralqx.config import ConfigManager
from neuralqx.config import ConfigValidationError
from neuralqx.config import _register_default_options
from neuralqx.config import create_default_config
from neuralqx.config import parse_sharding_axes


@pytest.mark.parametrize(
    "env,message",
    [
        (
            {
                "NEURALQX_MESH_SAMPLE_AXIS_NAME": "same",
                "NEURALQX_MESH_TENSOR_AXIS_NAME": "same",
            },
            "unique",
        ),
        ({"NEURALQX_DISTRIBUTED_PROCESS_ID": "0"}, "together"),
        (
            {
                "NEURALQX_DISTRIBUTED_COORDINATOR_ADDRESS": "localhost:9191",
                "NEURALQX_DISTRIBUTED_NUM_PROCESSES": "2",
                "NEURALQX_DISTRIBUTED_PROCESS_ID": "2",
            },
            "less than",
        ),
        (
            {"NEURALQX_DISTRIBUTED_LOCAL_DEVICE_IDS": "0,-2"},
            "NEURALQX_DISTRIBUTED_LOCAL_DEVICE_IDS",
        ),
    ],
)
def test_bad_mesh_or_rank_description_is_rejected_during_declaration(
    monkeypatch, env, message
):
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    with pytest.raises(ConfigValidationError, match=message):
        _register_default_options(ConfigManager())


@pytest.mark.parametrize(
    "raw,axes",
    [
        (None, ("samples",)),
        ("off", ()),
        ("replicated", ()),
        ([], ()),
        ("default", ("samples",)),
        ("all", ("samples", "operators", "tensor")),
        ("OP", ("samples", "operators")),
        ("tensor", ("tensor",)),
        ("ops;TP", ("operators", "tensor")),
        ("DATA + networks ops", ("samples", "operators", "tensor")),
        (["network", "chains", "chain", "SAMPLES"], ("samples", "tensor")),
    ],
)
def test_topology_presets_and_canonical_order(raw, axes):
    assert parse_sharding_axes(raw) == axes


@pytest.mark.parametrize("value", ["chains+magnetic", 7])
def test_unknown_topology_is_rejected(value):
    with pytest.raises(ConfigValidationError):
        parse_sharding_axes(value)


@pytest.mark.hypothesis
@given(st.lists(st.sampled_from(["samples", "operators", "tensor"]), max_size=12))
def test_axis_order_and_duplicate_names_never_change_a_policy(axes):
    expected = set(axes)
    if expected == {"operators"}:
        expected.add("samples")
    expected = tuple(
        name for name in ("samples", "operators", "tensor") if name in expected
    )
    assert (
        parse_sharding_axes(axes)
        == parse_sharding_axes(list(reversed(axes)))
        == expected
    )


def test_manual_cluster_setup_never_auto_initializes_and_errors_keep_the_cause(
    monkeypatch,
):
    cfg = create_default_config()
    attempts = []

    def unavailable(**kwargs):
        attempts.append(kwargs)
        raise RuntimeError("coordinator unavailable")

    monkeypatch.setattr(jax.distributed, "initialize", unavailable)
    cfg.distributed_auto_initialize = False
    cfg.distributed = True
    assert attempts == []
    with pytest.raises(ConfigError, match="initialize") as failure:
        with cfg.patch(distributed_auto_initialize=True):
            pytest.fail("unavailable coordinator allowed entry")
    assert str(failure.value.__cause__) == "coordinator unavailable"
    assert len(attempts) == 1 and not cfg.distributed_auto_initialize
