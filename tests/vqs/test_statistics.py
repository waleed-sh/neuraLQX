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


"""Chain diagnostics for ordinary and self-normalized expectation estimates."""

import numpy as np
import pytest

from neuralqx.operator import PenaltyCost
from tests.operators.reference import C

from .reference import PROPOSAL_COUNTS
from .reference import check_owned
from .reference import cost
from .reference import inverse_slope
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("importance", [False, True])
@pytest.mark.parametrize("factor", [0.0, -2.5, "nonlinear"])
def test_penalty_diagnostics_match_independent_chain_and_split_chain_moments(
    importance, factor
):
    state, (_, _, parent), p, labels = state_and_batch(importance=importance, chains=4)
    psi = wave(p)
    raw = (C @ psi) / psi
    mean = abs(psi) ** 2 @ raw / np.vdot(psi, psi)
    operator = cost(parent) if factor == "nonlinear" else PenaltyCost(parent, factor)
    scale = inverse_slope(mean) if factor == "nonlinear" else factor
    weights = (
        abs(psi[labels]) ** 2 / PROPOSAL_COUNTS[labels]
        if importance
        else np.ones(labels.shape)
    )
    influence = scale * (weights / weights.mean()) * (raw[labels] - mean)
    variance = np.var(influence)
    error = np.sqrt(np.var(influence.mean(axis=1)) / len(labels))
    half = labels.shape[1] // 2
    halves = influence.reshape(-1, half)
    rhat = (
        np.sqrt((half - 1) / half + np.var(halves.mean(axis=1)) / variance)
        if variance
        else np.nan
    )
    results = (
        state.expect(operator),
        state.expect_and_forces(operator)[0],
        state.expect_and_grad(operator)[0],
        state.expect_and_grad(operator, use_covariance=False)[0],
    )
    for stats in results:
        check_owned(stats.variance, variance)
        check_owned(stats.error_of_mean, error)
        check_owned(stats.r_hat, rhat)
