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


"""Global normalization and complete parameter derivatives on each supported mesh."""

import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES
from tests.sharding.nn.expectations import global_values
from tests.sharding.nn.expectations import mode_context
from tests.vqs.adaptation import check_adaptation
from tests.vqs.projected import check_projected_penalties
from tests.vqs.test_exact_derivatives import check_compact_squares

from .checks import check_layout
from .checks import check_tempered
from .residual import check_leakage

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("mixed", [False, True])
def test_compact_squares_reuse_target_programs_across_workers(tensor, mixed):
    if tensor > 1:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_compact_squares(tensor, mixed)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("importance", [False, True], ids=["Born", "importance"])
def test_dense_references_for_every_work_and_parameter_layout(mode, importance):
    with mode_context(mode) as width:
        check_layout(
            width,
            importance,
            (
                "hermitian-sequence",
                "adjoint-sequence",
                "coherent-square",
                "separate-squares",
                "nested",
                "penalty-sequence",
            ),
            stream=mode[1],
        )


@pytest.mark.parametrize("importance", [False, True])
def test_all_three_axes_preserve_complex_forces_square_interference_and_penalties(
    importance,
):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor partitions")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        assert tensor_mesh().devices.shape == (n // 4, 2, 2)
        check_layout(
            2,
            importance,
            (
                "hermitian-sequence",
                "coherent-square",
                "separate-squares",
                "inverse-square",
                "nested",
                "penalty-sequence",
            ),
            stream=True,
        )
        check_leakage(2, importance=importance, reciprocal=importance)
        check_projected_penalties(importance=importance, chains=n, width=2)
        if not importance:
            check_tempered(2)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_nonborn_score_and_direct_estimator_derivative_share_global_normalization(mode):
    with mode_context(mode) as width:
        check_tempered(width)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("importance", [False, True], ids=["Born", "importance"])
def test_leakage_into_an_unoccupied_output_has_the_dense_penalty_gradient(
    mode, importance
):
    with mode_context(mode) as width:
        check_leakage(width, importance=importance, reciprocal=importance)
        check_projected_penalties(
            importance=importance, chains=jax.device_count(), width=width
        )


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_adaptation_uses_global_gradient_variance_and_the_frozen_proposal(mode):
    with mode_context(mode) as width:
        check_adaptation(
            True, chains=jax.device_count() * 2, width=width, read=global_values
        )
