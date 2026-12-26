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


"""Associate native CPU or accelerator work with the same physical result on each mesh."""

import pytest

import jax
from neuralqx import profile as p
from tests.sharding.layouts import execution
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES
from tests.sharding.nn.expectations import mode_context

from .runtime import capture

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_capture_does_not_change_importance_sampled_expectations_or_gradients(
    mode, tmp_path
):
    with mode_context(mode) as width:
        capture(tmp_path, mode, width, p.ProfileOptions(detail="developer"))


def test_all_three_axes_capture_a_single_global_workload(tmp_path):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor groups")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        capture(
            tmp_path,
            (True, True, True),
            2,
            p.ProfileOptions(level="trace", detail="detailed"),
        )
