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


"""Sampler restart and continuation across compatible and incompatible partitions."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.utils.io.serialization.errors import CheckpointError
from neuralqx.vqs import VariationalState
from tests.sharding.layouts import execution

from .checkpoint import equal_local_slices
from .checkpoint import round_trip
from .checkpoint import sampling_state
from .history import finite_log
from .history import history_sampler

pytestmark = pytest.mark.multidevice


@pytest.mark.parametrize("cached", [False, True])
def test_checkpoint_continues_each_device_stream(tmp_path, cached):
    with execution():
        round_trip(tmp_path / "chains.nqx", cached)


def test_restored_custom_rule_buffers_update_the_same_chains(tmp_path):
    with execution():
        sampler = history_sampler(False)
        options = dict(
            sampler=sampler,
            apply_fn=finite_log,
            parameters=jnp.zeros(1),
            n_samples=3 * sampler.n_chains,
        )
        original = VariationalState(**options, seed=7)
        original.sample()
        path = tmp_path / "histories.nqx"
        original.save(path)
        restored = VariationalState(**options, seed=44)
        restored.load(path)
        for field in ("tags", "visits"):
            equal_local_slices(
                original.sampler_state.rule_state[field],
                restored.sampler_state.rule_state[field],
            )
        a, b = original.sample()[0], restored.sample()[0]
        equal_local_slices(a, b)
        equal_local_slices(
            original.sampler_state.rule_state["visits"],
            restored.sampler_state.rule_state["visits"],
        )


def test_different_partition_count_requires_restart_and_keeps_model_parameters(
    tmp_path,
):
    path = tmp_path / "repartition.nqx"
    with execution(samples=False):
        source = sampling_state(jax.device_count() * 5, 27)
        source.sample()
        source.save(path)
    with execution():
        restored = sampling_state(5, 52)
        with pytest.raises(
            CheckpointError, match=r"partition|sharding|configuration|topology"
        ):
            restored.load(path)
        restored.load(path, sampler_mode="restart", sampler_seed=101)
        other = sampling_state(5, 194)
        other.load(path, sampler_mode="restart", sampler_seed=101)
        np.testing.assert_array_equal(restored.parameters, source.parameters)
        np.testing.assert_array_equal(restored.sample()[0], other.sample()[0])
