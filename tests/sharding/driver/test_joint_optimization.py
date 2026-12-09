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


"""Check both sides of the physical update under every execution layout."""

import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.driver.reference import check_heterogeneous_step
from tests.driver.reference import check_joint_steps
from tests.sharding.layouts import execution
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES
from tests.sharding.nn.expectations import mode_context

from .sampling import check_live_step

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
@pytest.mark.parametrize("multi", [False, True], ids=("single-vmc", "multi-vmc"))
def test_dense_gradients_and_optimizer_continuation_across_layouts(mode, multi):
    with mode_context(mode) as width:
        check_joint_steps(
            (0, 2) if multi else (1,),
            width=width,
            chains=jax.device_count(),
            multi=multi,
        )


def test_all_three_axes_update_three_states_against_every_pair_of_the_gram_matrix():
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
        check_joint_steps(width=2, chains=n)
        check_live_step(2)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_real_markov_chains_and_logged_energies_predict_the_accepted_update(mode):
    with mode_context(mode) as width:
        check_live_step(width)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_unequal_real_and_complex_network_trees_receive_their_own_physical_force(mode):
    with mode_context(mode) as width:
        check_heterogeneous_step(width=width, chains=jax.device_count())
