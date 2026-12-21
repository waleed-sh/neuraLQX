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


"""Batch and incremental estimates against explicitly summed chain populations."""

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.utils.stats import OnlineStats
from neuralqx.utils.stats import Stats
from neuralqx.utils.stats import online_statistics
from neuralqx.utils.stats import statistics
from neuralqx.utils.stats.formatting import format_stat_scalar
from neuralqx.utils.stats.rhat import chain_mean_variance
from neuralqx.utils.stats.shape import as_chain_matrix
from neuralqx.utils.stats.shape import flattened_sample_count


def moments(matrix, *, split):
    x = np.asarray(matrix, dtype=np.complex128)
    chains, n = x.shape
    mean = x.mean()
    variance = np.mean(abs(x - mean) ** 2)
    between = np.var(x.mean(axis=1))
    error = np.sqrt(between / chains if chains > 1 else variance / n)
    if chains == 1 and n >= 4 and variance > 0:
        # Direct lag products are independent of the FFT and streaming code.
        y = x[0] - mean
        corr = np.correlate(y, y, "full")[n - 1 :].real / (n * variance)
        pairs = corr[: 2 * (n // 2)].reshape(-1, 2).sum(axis=1)
        tau = np.maximum(0, np.minimum.accumulate(pairs)).sum() - 0.5
        error = np.sqrt(2 * tau * variance / n) if tau > 0 else np.nan
    if split:
        n = n // 2
        if n:
            between = np.var(x[:, : 2 * n].reshape(2 * chains, n).mean(axis=1))
    rhat = (
        np.sqrt((n - 1) / n + between / variance)
        if chains > 1 and n > 1 and variance
        else np.nan
    )
    return mean, variance, error, rhat


def check_stats(actual, matrix, *, split):
    expected = moments(matrix, split=split)
    assert int(actual.n_samples) == matrix.size
    np.testing.assert_allclose(
        [actual.mean, actual.variance, actual.error, actual.R_hat],
        expected,
        atol=1e-5,
        rtol=2e-6,
    )


@pytest.mark.jaxjit
@pytest.mark.parametrize("kind", ["int", "bool", "real", "complex"])
@pytest.mark.parametrize("shape", [(1, 1), (1, 9), (3, 5), (4, 8)])
def test_running_and_batch_moments_preserve_means_within_and_between_chains(
    kind, shape
):
    rng = np.random.default_rng(72)
    x = rng.integers(-7, 9, shape)
    if kind == "bool":
        x = x > 0
    elif kind == "real":
        x = x * 0.0625 + 2.25
    elif kind == "complex":
        x = x - 0.3j * rng.normal(size=shape)
    check_stats(statistics(x), x, split=True)
    total = None
    for part in np.array_split(x, min(3, shape[1]), axis=1):
        total = online_statistics(part, total)
    check_stats(total.to_stats(), x, split=False)


@pytest.mark.jaxjit
@pytest.mark.parametrize("axis", [0, 1, -1, None])
def test_axis_order_jit_and_derivative_of_population_variance(axis):
    x = np.arange(24, dtype=float).reshape(2, 3, 4)
    matrix = (
        x.reshape(1, -1)
        if axis is None
        else np.moveaxis(x, axis, 0).reshape(x.shape[axis], -1)
    )
    check_stats(
        jax.jit(lambda y: statistics(y, chain_axis=axis))(x), matrix, split=True
    )
    gradient = jax.grad(lambda y: statistics(y, chain_axis=axis).variance)(
        jnp.asarray(x)
    )
    np.testing.assert_allclose(gradient, 2 * (x - x.mean()) / x.size, atol=1e-6)
    assert flattened_sample_count(x) == x.size


def test_empty_chunks_are_neutral_and_chain_shape_is_validated():
    x = np.array([[0, 1, 5], [2, 3, 4]], dtype=float)
    empty = OnlineStats.empty(2)
    assert np.isnan(empty.to_stats().mean) and int(empty.to_stats().n_samples) == 0
    before = empty.update(x)
    check_stats(before.update(x[:, :0]).to_stats(), x, split=False)
    check_stats(empty.update(x[:, :0]).update(x).to_stats(), x, split=False)
    assert as_chain_matrix(3).shape == (1, 1)
    with pytest.raises(ValueError):
        before.update(x[:1])
    with pytest.raises(ValueError):
        OnlineStats.empty(0)
    with pytest.raises(ValueError):
        statistics(x, chain_axis=2)
    np.testing.assert_allclose(
        chain_mean_variance(jnp.asarray(x), valid=jnp.array([True, False])), 0
    )


@pytest.mark.parametrize(
    "value,text",
    [
        (2 + 0j, "2.000"),
        (-3 - 4j, "-3.000-4.000j"),
        (1 + 2j, "1.000+2.000j"),
        (0, "0.000"),
        (float("inf"), "inf"),
        (-float("inf"), "-inf"),
        (float("nan"), "nan"),
        (0.0002, "2.000e-04"),
        ("missing", "missing"),
    ],
)
def test_display_keeps_signs_magnitude_and_undefined_diagnostics(value, text):
    assert format_stat_scalar(value) == text
    s = Stats(1 + 2j, 4, 0.5, 6, 1.2)
    assert s.real().mean == 1 and s.imag().mean == 2 and s.Sigma == 0.5
    assert s.to_compound() == (
        "Mean",
        {"Mean": 1 + 2j, "Variance": 4, "Sigma": 0.5, "R_hat": 1.2, "N": 6},
    )
    assert "1.200" in repr(s) and "R̂" not in repr(s.replace(r_hat=np.nan))


@pytest.mark.parametrize("old_checkpoint", [False, True])
def test_one_more_observation_after_float32_integer_boundary(old_checkpoint):
    with jax.enable_x64(False):
        n = 2**24
        acc = OnlineStats.empty(1).replace(
            n_samples=jnp.array(n),
            chain_count=jnp.array(
                [n], dtype=jnp.float32 if old_checkpoint else jnp.int32
            ),
        )
        result = acc.update(jnp.array([1.0]))
        assert int(result.chain_count[0]) == n + 1 and int(result.n_samples) == n + 1
        np.testing.assert_allclose(result.chain_mean, [1 / (n + 1)], rtol=2e-6)


def test_complex_stream_can_follow_real_warmup_and_empty_chains_have_clear_error():
    raw = np.array([[0, 1, 1 + 2j], [2, 2, 0 - 1j]])
    result = OnlineStats.from_data(raw[:, :2].real).update(raw[:, 2:])
    check_stats(result.to_stats(), raw, split=False)
    with pytest.raises(ValueError, match="n_chains"):
        OnlineStats.from_data(jnp.empty((0, 3)))


@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_low_precision_observables_have_finite_moments_for_large_bin_sums(dtype):
    raw = 2048 + 16 * (np.arange(512).reshape(2, 256) % 4)
    draws = jnp.asarray(raw, dtype=dtype)
    check_stats(statistics(draws), raw, split=True)
    stream = OnlineStats.from_data(draws[:, :100]).update(draws[:, 100:])
    check_stats(stream.to_stats(), raw, split=False)


@given(
    draws=st.lists(st.integers(-12, 12), min_size=12, max_size=12),
    split=st.integers(0, 6),
    factor=st.sampled_from([1j, -1j, -2, 0.5j]),
    shift=st.integers(-20, 20),
)
def test_complex_affine_changes_and_stream_boundaries_preserve_the_statistics(
    draws, split, factor, shift
):
    x = np.asarray(draws).reshape(2, 6)
    transformed = x[::-1] * factor + shift
    expected_mean, expected_var, expected_error, expected_rhat = moments(x, split=True)
    observed = statistics(transformed)
    np.testing.assert_allclose(
        [observed.mean, observed.variance, observed.error, observed.R_hat],
        [
            factor * expected_mean + shift,
            abs(factor) ** 2 * expected_var,
            abs(factor) * expected_error,
            expected_rhat,
        ],
        atol=1e-5,
        rtol=2e-6,
    )
    acc = OnlineStats.from_data(transformed[:, :split]).update(transformed[:, split:])
    check_stats(acc.to_stats(), transformed, split=False)
