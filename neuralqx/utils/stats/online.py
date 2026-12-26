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


"""Online Monte Carlo statistics based on parallel Welford updates."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import Struct

from ._autocorrelation import _empty_lags
from ._autocorrelation import _stream_stats
from ._autocorrelation import _update_lags
from ._autocorrelation import _validate_lag
from .core import Stats
from .rhat import r_hat_from_mean_variance
from .shape import _moment_dtype
from .shape import as_chain_matrix


class OnlineStats(Struct):
    """Streaming scalar statistics for chain-major Monte Carlo data.

    The accumulator keeps per-chain counts, means, and M2 sums. Updates merge a
    full batch per chain using the parallel Welford formula, avoiding repeated
    passes over historical data. The resulting ``R̂`` is the online chain
    diagnostic from accumulated chain means and within-chain variances. Exact
    split ``R̂`` is available in the one-shot :func:`statistics` path where raw
    chain histories are still present.

    By default a single chain tracks products through lag 511, including
    pairs crossing batch boundaries. Multiple chains use the empirical
    variance of their independent means. Pass a positive ``max_lag`` to
    track correlations for all chains, or zero to keep moments alone.
    Storage is proportional to the number of chains times ``max_lag``.
    Choose a lag well beyond the observable's correlation time and check
    stability against a longer window for slowly mixing chains.
    """

    chain_count: Any
    chain_mean: Any
    chain_m2: Any
    n_samples: Any
    lags: Any = None

    @classmethod
    def empty(
        cls, n_chains: int, dtype: Any = jnp.float64, *, max_lag: int | None = None
    ) -> OnlineStats:
        """Create an empty accumulator for ``n_chains`` independent chains."""
        n_chains = int(n_chains)
        if n_chains <= 0:
            raise NeuralqxValueError("n_chains must be positive.")
        if max_lag is None:
            max_lag = 511 if n_chains == 1 else 0
        _validate_lag(max_lag)
        return cls(
            lags=_empty_lags(n_chains, max_lag, _moment_dtype(dtype)),
            chain_count=jnp.zeros((n_chains,), dtype=int),
            chain_mean=jnp.zeros((n_chains,), dtype=_moment_dtype(dtype)),
            chain_m2=jnp.zeros((n_chains,), dtype=float),
            n_samples=jnp.asarray(0, dtype=int),
        )

    @classmethod
    def from_data(
        cls, values: Any, *, chain_axis: int | None = 0, max_lag: int | None = None
    ) -> OnlineStats:
        """Create an accumulator initialized from ``values``."""
        matrix = as_chain_matrix(values, chain_axis=chain_axis)
        return cls.empty(matrix.shape[0], matrix.dtype, max_lag=max_lag).update(
            matrix, chain_axis=0
        )

    @property
    def n_chains(self) -> int:
        """Number of independent chains."""
        return int(self.chain_count.shape[0])

    def update(self, values: Any, *, chain_axis: int | None = 0) -> OnlineStats:
        """Return a new accumulator with ``values`` merged in."""
        matrix = as_chain_matrix(values, chain_axis=chain_axis)
        if matrix.shape[0] != self.n_chains:
            raise NeuralqxValueError(
                f"Number of chains changed: expected {self.n_chains}, got {matrix.shape[0]}."
            )
        if matrix.shape[1] == 0:
            return self
        return _online_update(self, matrix)

    def to_stats(self) -> Stats:
        """Convert accumulated state to a scalar ``Stats`` object."""
        return _online_to_stats(self)

    def __repr__(self) -> str:
        return repr(self.to_stats())


@jax.jit
def _online_update(accumulator: OnlineStats, matrix: jax.Array) -> OnlineStats:
    n_batch = matrix.shape[1]
    # Fractional occupancies and complex observables both need an inexact mean.
    mean_dtype = _moment_dtype(accumulator.chain_mean, matrix)
    # Counts in older persisted accumulators are floating point. Resume them
    # in integer coordinates so a single draw still increments a large count.
    old_count = accumulator.chain_count.astype(accumulator.n_samples.dtype)
    new_count = old_count + n_batch
    safe_count = jnp.maximum(new_count, 1)
    matrix = matrix.astype(mean_dtype)
    lags = accumulator.lags
    if lags is not None:
        # Keep the entire Welford update in coordinates relative to the
        # first observation. Adding a large offset back on every step can
        # round away the change in mean on a long float32 stream.
        origin = jnp.where(old_count == 0, matrix[:, 0], lags.origin)
        previous = lags.total / jnp.maximum(old_count, 1)
        lags = _update_lags(lags, matrix, old_count)
    else:
        origin = matrix[:, 0]
        previous = accumulator.chain_mean - origin

    shifted = matrix - origin[:, None]
    batch_mean = jnp.mean(shifted, axis=1)
    batch_m2 = jnp.sum(jnp.abs(shifted - batch_mean[:, None]) ** 2, axis=1)
    delta = jnp.where(old_count == 0, 0, batch_mean - previous)
    if lags is not None:
        chain_mean = origin + lags.total / safe_count
    else:
        merged = accumulator.chain_mean + delta * (n_batch / safe_count)
        chain_mean = jnp.where(old_count == 0, origin + batch_mean, merged)
    chain_m2 = (
        accumulator.chain_m2
        + batch_m2
        + jnp.abs(delta) ** 2 * ((old_count / safe_count) * n_batch)
    )
    return accumulator.replace(
        lags=lags,
        chain_count=new_count,
        chain_mean=chain_mean.astype(mean_dtype),
        chain_m2=chain_m2,
        n_samples=accumulator.n_samples + matrix.size,
    )


@jax.jit
def _online_to_stats(accumulator: OnlineStats) -> Stats:
    total = jnp.sum(accumulator.chain_count)
    safe_total = jnp.maximum(total, 1.0)
    counts = accumulator.chain_count
    n_valid = jnp.sum(counts > 0)
    lags = accumulator.lags
    if accumulator.n_chains == 1:
        mean = accumulator.chain_mean[0]
        chain_mean_var = jnp.zeros((), mean.real.dtype)
        global_m2 = accumulator.chain_m2[0]
        if lags is not None:
            relative_mean = lags.total / safe_total
    else:
        # Correct the rounding error in the first estimate of the mean
        # using a second moment of *small* residuals. The sums here are
        # independent, so no additional synchronization phase is needed.
        estimate = jnp.sum(counts * accumulator.chain_mean) / safe_total
        if lags is None:
            residual = accumulator.chain_mean - estimate
        else:
            residual = (lags.origin - estimate) + lags.total / jnp.maximum(counts, 1)
        correction = jnp.sum(counts * residual) / safe_total
        mean = estimate + correction
        if lags is not None:
            relative_mean = (estimate - lags.origin) + correction
        squares = jnp.abs(residual) ** 2
        between = jnp.sum(counts * squares) - total * jnp.abs(correction) ** 2
        global_m2 = jnp.sum(accumulator.chain_m2) + jnp.maximum(between, 0)
        valid = jnp.maximum(n_valid, 1)
        residual_mean = jnp.sum(jnp.where(counts > 0, residual, 0)) / valid
        chain_mean_var = jnp.maximum(
            jnp.sum(jnp.where(counts > 0, squares, 0)) / valid
            - jnp.abs(residual_mean) ** 2,
            0,
        )
    variance = global_m2 / safe_total
    single_chain_error = jnp.sqrt(variance / safe_total)
    chain_error = jnp.sqrt(chain_mean_var / jnp.maximum(n_valid, 1))
    error = jnp.where(n_valid > 1, chain_error, single_chain_error)

    n_per_chain = safe_total / jnp.maximum(n_valid, 1)
    r_hat = r_hat_from_mean_variance(
        chain_mean_var,
        variance,
        chain_length=n_per_chain,
        valid=n_valid > 1,
    )

    mean_nan = jnp.asarray(jnp.nan, dtype=mean.dtype)
    real_nan = jnp.asarray(jnp.nan, dtype=variance.dtype)
    # For independent chains the dispersion of chain means already
    # includes time correlations. It costs no lag buffer or transforms.
    tau = jnp.where(
        (variance > 0) & (chain_mean_var > 0),
        n_per_chain * chain_mean_var / jnp.where(variance > 0, 2 * variance, 1),
        real_nan,
    )
    stats = Stats(
        tau_int=tau,
        mean=jnp.where(total > 0, mean, mean_nan),
        variance=jnp.where(total > 0, variance, real_nan),
        error_of_mean=jnp.where(total > 0, error, real_nan),
        n_samples=accumulator.n_samples,
        r_hat=r_hat,
    )
    if accumulator.lags is not None:
        return _stream_stats(accumulator.lags, stats, counts, relative_mean)
    return stats


def online_statistics(
    values: Any,
    accumulator: OnlineStats | None = None,
    *,
    chain_axis: int | None = 0,
    max_lag: int | None = None,
) -> OnlineStats:
    """Merge a batch into a stream, preserving the order within each chain.

    Set ``max_lag`` on the first batch. The fixed lag capacity can be reused
    under JIT as the accumulated sample count grows. The chain order, target
    distribution and observable must stay fixed across updates.
    """
    if accumulator is None:
        return OnlineStats.from_data(values, chain_axis=chain_axis, max_lag=max_lag)
    if max_lag is not None:
        _validate_lag(max_lag)
        active = 0 if accumulator.lags is None else accumulator.lags.tail.shape[1]
        if max_lag != active:
            raise NeuralqxValueError("max_lag cannot change during accumulation.")
    return accumulator.update(values, chain_axis=chain_axis)


__all__ = ["OnlineStats", "online_statistics"]
