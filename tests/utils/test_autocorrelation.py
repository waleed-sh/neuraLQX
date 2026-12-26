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


"""Autocorrelation diagnostics against direct products and known random processes."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.signal import lfilter

import jax
from neuralqx.utils.stats import OnlineStats
from neuralqx.utils.stats import online_statistics
from neuralqx.utils.stats import statistics


def direct_time(x, lag):
    """Compute initial monotone pairs using explicit within-chain products."""
    y = np.array(x, dtype=np.complex128, copy=True)
    y -= y.mean()
    products = np.array(
        [
            np.vdot(y[:, : y.shape[1] - k], y[:, k:]).real
            for k in range(min(lag + 1, y.shape[1]))
        ]
    )
    tau, previous = -0.5, np.inf
    for a, b in zip(products[::2], products[1::2], strict=False):
        previous = min(previous, (a + b) / products[0])
        if previous <= 0:
            break
        tau += previous
    return tau if tau > 0 else np.nan


@pytest.mark.parametrize("kind", [np.float32, np.complex64, np.float64, np.complex128])
@pytest.mark.parametrize("lag", [7, 32, 127])
def test_fft_and_stream_preserve_lag_pairs_across_irregular_batches(lag, kind):
    rng = np.random.default_rng(42)
    noise = rng.normal(size=(4, 179))
    if np.issubdtype(kind, np.complexfloating):
        noise = noise + 1j * rng.normal(size=noise.shape)
    x = lfilter([1.0], [1.0, -0.84], noise).astype(kind)
    expected = direct_time(x, lag)
    acc = OnlineStats.empty(len(x), dtype=kind, max_lag=lag)
    for block in np.split(x, [0, 1, 3, 10, 28, 29, 171], axis=1):
        acc = acc.update(block.T, chain_axis=-1)
    for stats in (statistics(x, method="fft", max_lag=lag), acc.to_stats()):
        np.testing.assert_allclose(stats.tau_int, expected, rtol=2e-5)
        np.testing.assert_allclose(stats.ess, x.size / (2 * expected), rtol=2e-5)
        np.testing.assert_allclose(
            stats.error, np.sqrt(np.var(x) / stats.ess), rtol=2e-5
        )
    assert acc.lags.tail.shape == (len(x), lag)


def test_stationary_single_chain_uncertainty_tracks_the_variance_of_replicate_means():
    # rho = 99/101 gives tau_int = 50 in the independent-draw = 1/2 convention.
    rho = 99 / 101
    rng = np.random.default_rng(121)
    x = rng.standard_normal((128, 8192))
    x[:, 1:] *= np.sqrt(1 - rho**2)
    x = lfilter([1], [1, -rho], x, axis=1)
    stats = jax.vmap(statistics)(jnp.asarray(x))
    measured = np.std(x.mean(axis=1), ddof=1)
    rms = np.sqrt(np.mean(np.asarray(stats.error) ** 2))
    assert rms == pytest.approx(measured, rel=0.18)
    assert np.mean(stats.tau_int) == pytest.approx(50, rel=0.2)
    assert 8 < rms / np.sqrt(np.mean(x.var(axis=1)) / x.shape[1]) < 12
    single = statistics(x[0])
    shuffled = statistics(rng.permutation(x[0]))
    assert single.error > 4 * shuffled.error
    blocked = statistics(x[0], method="blocking", block_size=256)
    assert blocked.error > 4 * shuffled.error


@pytest.mark.parametrize("n", [4, 9, 64, 513])
def test_constants_and_empty_samples_have_no_normalized_time(n):
    for chains in (1, 4):
        x = jnp.full((chains, n), 0.1, jnp.float32)
        for s in (
            statistics(x),
            statistics(x, method="fft"),
            online_statistics(x).to_stats(),
            statistics(x, method="blocking"),
        ):
            assert float(s.error) == float(s.variance) == 0
            assert np.isnan(s.tau_int) and np.isnan(s.effective_sample_size)
        assert np.isnan(statistics(x[:, :0]).error)


def test_iid_and_blocking_are_explicit_and_never_join_distinct_chains():
    x = np.arange(46.0).reshape((2, 23))
    iid = statistics(x, method="iid")
    assert iid.tau_int == 0.5 and iid.ess == x.size
    np.testing.assert_allclose(iid.error, np.std(x) / np.sqrt(x.size))
    blocks = x[:, :20].reshape(2, 4, 5).mean(-1)
    s = statistics(x, method="blocking", block_size=5)
    np.testing.assert_allclose(s.error, blocks.std(ddof=1) * np.sqrt(5 / x.size))
    np.testing.assert_allclose(s.mean, x.mean())
    assert OnlineStats.from_data(x).lags is None
    assert np.isnan(statistics(x[0, :3]).tau_int)
    for options in (
        dict(method="other"),
        dict(max_lag=-1),
        dict(max_lag=1.2),
        dict(method="blocking", block_size=24),
        dict(block_size=2),
    ):
        with pytest.raises(ValueError):
            statistics(x, **options)
    with pytest.raises(ValueError, match="max_lag"):
        online_statistics(x, online_statistics(x, max_lag=9), max_lag=11)


def test_streaming_lag_window_is_static_and_does_not_retrace_after_filling():
    calls = []

    @jax.jit
    def step(state, values):
        calls.append(True)
        state = state.update(values)
        return state, state.to_stats().error

    state = OnlineStats.empty(1, dtype=jnp.float32, max_lag=31)
    x = np.random.default_rng(17).normal(size=(9, 1, 13)).astype(np.float32)
    for batch in x:
        state, error = step(state, batch)
    assert len(calls) == 1
    np.testing.assert_allclose(
        error, statistics(x.reshape(-1), max_lag=31).error, rtol=2e-5
    )


def test_fixed_executable_repeats_reductions_bit_for_bit():
    # These are genuine device reductions on every backend, including CUDA.
    # Run the same executable repeatedly with many contributions per output.
    x = jnp.asarray(np.random.default_rng(7).normal(size=(64, 513)), jnp.float32)

    @jax.jit
    def run(x):
        stream = online_statistics(x[:, :251], max_lag=63).update(x[:, 251:])
        return (
            statistics(x, method="fft"),
            stream.to_stats(),
            statistics(x, method="blocking"),
        )

    expected = [np.asarray(v).tobytes() for v in jax.tree.leaves(run(x))]
    for _ in range(8):
        actual = [np.asarray(v).tobytes() for v in jax.tree.leaves(run(x))]
        assert actual == expected


@pytest.mark.parametrize("chains", [1, 4])
def test_lag_products_retain_float32_fluctuations_on_a_large_background(chains):
    rng = np.random.default_rng(42)
    noise = rng.normal(size=(chains, 4352))
    x = (1e6 + lfilter([1.0], [1.0, -0.8], noise)).astype(np.float32)
    expected = direct_time(x, 127)
    state = OnlineStats.empty(chains, dtype=jnp.float32, max_lag=127)
    for batch in np.split(x, 128, axis=1):
        state = state.update(batch)
    stream = state.to_stats()
    for stats in (statistics(x, max_lag=127), stream):
        np.testing.assert_allclose(
            stats.variance, np.var(x, dtype=np.float64), rtol=2e-5
        )
        np.testing.assert_allclose(stats.tau_int, expected, rtol=3e-5)
