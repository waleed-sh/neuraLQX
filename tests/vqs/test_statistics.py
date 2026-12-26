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
from neuralqx.utils.stats import statistics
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


@pytest.mark.parametrize("importance", [False, True])
def test_local_statistics_use_the_ordered_influence_series(importance):
    state, (_, _, parent), p, labels = state_and_batch(importance=importance, chains=4)
    psi = wave(p)
    raw = ((C @ psi) / psi)[labels]
    weights = (
        abs(psi[labels]) ** 2 / PROPOSAL_COUNTS[labels]
        if importance
        else np.ones(labels.shape)
    )
    mean = np.average(raw, weights=weights)
    influence = (raw - mean) * weights / weights.mean()
    summary = state.local_estimators(parent).to_stats(method="fft", max_lag=5)
    expected = statistics(influence, method="fft", max_lag=5)
    check_owned(summary.mean, mean)
    check_owned(summary.error, expected.error)
    check_owned(summary.tau_int, expected.tau_int)


@pytest.mark.parametrize("chains", [1, 4])
def test_precision_target_collects_fresh_batches_and_keeps_chain_boundaries(chains):
    state, (_, _, op), p, _ = state_and_batch(chains=chains)
    reference, _, _, _ = state_and_batch(chains=chains)
    batches = [np.asarray(reference.sample()[0]) for _ in range(3)]
    result = state.expect_to_precision(
        op, atol=100, min_samples_per_chain=17, max_batches=3, max_lag=15, chunk_size=4
    )
    psi = wave(p)
    values = ((C @ psi) / psi)[np.concatenate(batches, axis=1)[..., 0].astype(int)]
    expected = statistics(values, max_lag=15)
    np.testing.assert_array_equal(state.samples, batches[-1])
    assert result.n_samples == values.size
    check_owned(result.mean, expected.mean)
    check_owned(result.error, expected.error)
    check_owned(result.tau_int, expected.tau_int)


def test_precision_target_validates_before_sampling_and_honors_the_budget():
    state, (_, _, op), _, _ = state_and_batch()
    cached = state.samples
    for kwargs in (
        {},
        dict(atol=-1),
        dict(rtol=np.nan),
        dict(atol=1, max_lag=0),
        dict(atol=1, max_batches=0),
        dict(atol=1, min_samples_per_chain=3),
        dict(atol=1, samples=cached),
    ):
        with pytest.raises(ValueError):
            state.expect_to_precision(op, **kwargs)
    weighted, _, _, _ = state_and_batch(importance=True)
    for vstate, observable in [
        (weighted, op),
        (state, cost(op)),
        (state, [op, cost(op)]),
    ]:
        with pytest.raises(NotImplementedError, match="ordinary"):
            vstate.expect_to_precision(observable, atol=1e-2)
    assert state.samples is cached
    with pytest.raises(RuntimeError, match="2 batches"):
        state.expect_to_precision(
            op, rtol=1e-15, min_samples_per_chain=5, max_batches=2
        )
