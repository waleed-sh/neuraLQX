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


"""Small-space enumeration and bounded diagnostic sampling fallbacks."""

from types import SimpleNamespace

import numpy as np
import pytest

from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    build_hilbert_support_lookup,
)
from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    illegal_local_state_positions,
)
from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    sample_source_states,
)


@pytest.mark.parametrize(
    "basis,expected",
    [
        ([-1, 0, 1], (0, 2)),
        ([-1, 0.5, 2], (1,)),
        ([], ()),
        ([[0, 1]], ()),
        (None, ()),
    ],
)
def test_off_grid_diagnostic_reports_exact_site_positions(basis, expected):
    assert illegal_local_state_positions(np.array([2, 0, 0.5]), basis) == expected


@pytest.mark.parametrize("invalid_sample", [np.zeros((0, 2)), np.zeros((1, 2, 3))])
@pytest.mark.parametrize("valid_numbers", [False, True])
def test_unusable_sampler_and_ranker_fall_back_to_bounded_basis(
    invalid_sample, valid_numbers
):
    expected = np.array([[0, 1], [1, 0]])
    calls = []

    def rank(numbers):
        calls.append("rank")
        return expected[numbers] if valid_numbers else invalid_sample

    def enumerate_all():
        calls.append("enumerate")
        return expected

    h = SimpleNamespace(
        n_states=2,
        random_state=lambda key, size: invalid_sample,
        numbers_to_states=rank,
        all_states=enumerate_all,
    )
    rows = sample_source_states(h, max_samples=2)
    np.testing.assert_array_equal(rows, expected)
    assert calls == (["rank"] if valid_numbers else ["rank", "enumerate"])
    assert build_hilbert_support_lookup(h, max_states=2) == {(0, 1), (1, 0)}
    assert build_hilbert_support_lookup(h, max_states=0) is None


@pytest.mark.parametrize("rows", [np.zeros((0, 2)), np.zeros((2, 3, 4))])
def test_failed_small_enumeration_is_reported_as_unavailable(rows):
    h = SimpleNamespace(n_states=2, all_states=lambda: rows)
    assert sample_source_states(h, max_samples=2) is None
