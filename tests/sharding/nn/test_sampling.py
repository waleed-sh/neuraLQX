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


"""Monte Carlo, projector support and energy covariance gradients on mixed meshes."""

import pytest

from tests.nn.reference import MODELS

from .sampling import check_sampler

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize(
    "mode,projected",
    [
        ((True, False, False), False),
        ((False, False, True), True),
        ((True, True, True), True),
    ],
    ids=["sample-only", "projected-tensor", "projected-all_three_axes"],
)
def test_realized_chains_local_energies_and_covariance_gradient(kind, mode, projected):
    check_sampler(kind, mode, projected)
