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


"""Compare every estimator family with explicit sums and coordinate differences."""

import pytest

from neuralqx.config import config

from .reference import check_estimate
from .reference import check_forces
from .reference import state_and_batch

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize(
    "kind",
    [
        "hermitian",
        "hermitian-sequence",
        "nonhermitian",
        "adjoint-sequence",
        "square",
        "separate-squares",
        "coherent-square",
        "inverse",
        "inverse-square",
        "nested",
        "linear-complex",
        "complex-scaled-square",
        "mixed-actions",
        "penalty-sequence",
    ],
)
@pytest.mark.parametrize("importance", [False, True], ids=["Born", "fixed-proposal"])
def test_dense_values_variance_and_each_cartesian_derivative(kind, importance):
    case = state_and_batch(importance=importance, chains=2)
    check_estimate(case, kind, importance=importance, chunk_size=5)


@pytest.mark.parametrize(
    "kind", ["hermitian", "hermitian-sequence", "inverse", "nested"]
)
@pytest.mark.parametrize("importance", [False, True])
def test_complex_covariance_on_mixed_real_and_nonholomorphic_parameters(
    kind, importance
):
    case = state_and_batch(importance=importance, chains=2)
    check_forces(case, kind, chunk_size=5)


@pytest.mark.parametrize(
    "kind", ["hermitian", "nonhermitian", "coherent-square", "nested"]
)
@pytest.mark.parametrize(
    "importance", [False, True], ids=["tempered", "corrected-to-Born"]
)
def test_nonborn_density_and_score_contribution(kind, importance):
    case = state_and_batch(importance=importance, power=1.25, log_shift=170.0)
    check_estimate(case, kind, importance=importance, power=1.25, covariance=False)


@pytest.mark.parametrize(
    "kind", ["hermitian", "nonhermitian", "separate-squares", "inverse-square"]
)
@pytest.mark.parametrize("importance", [False, True])
def test_compaction_and_streaming_preserve_interference_and_derivatives(
    kind, importance
):
    # These 192 rows exceed the planner's small-batch fallback even for one
    # three-column action. Other device layouts run the ordinary streaming path.
    case = state_and_batch(importance=importance, chains=32, log_shift=-170.0)
    with config.patch(experimental_connection_deduplication=True):
        check_estimate(
            case,
            kind,
            importance=importance,
            covariance=False,
            connection_deduplication=True,
            operator_streaming=True,
            operator_streaming_chunk_size=2,
            chunk_size=5,
        )
