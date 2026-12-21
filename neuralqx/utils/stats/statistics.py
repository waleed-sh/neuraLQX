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


"""One-shot chain-aware Monte Carlo statistics."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxValueError

from ._autocorrelation import _blocking_stats
from ._autocorrelation import _fft_stats
from ._autocorrelation import _validate_lag
from .core import Stats
from .online import OnlineStats
from .rhat import split_r_hat
from .shape import _moment_dtype
from .shape import as_chain_matrix


def statistics(
    values: Any,
    *,
    chain_axis: int | None = 0,
    method: str = "auto",
    max_lag: int | None = None,
    block_size: int | None = None,
) -> Stats:
    """Summarize draws from a stationary scalar Monte Carlo observable.

    Args:
        values: Real or complex data. Preserve chronological order inside
            each chain. A vector represents one chain.
        chain_axis: Axis indexing independent chains. All other axes form
            the ordered draws. None treats the whole array as one chain.
        method: ``"auto"`` uses the dispersion of independent chain means
            for multiple chains and ``"fft"`` for one chain. ``"fft"`` pools
            linear autocovariances around the global mean and uses Geyer's
            initial monotone sequence for reversible chains. ``"blocking"``
            estimates the long-run variance from complete, nonoverlapping
            blocks. ``"iid"`` assumes independent draws explicitly.
        max_lag: Largest lag for the FFT estimate. By default all complete
            lag pairs are eligible. Setting this option selects FFT in auto
            mode. Use a static integer when compiling.
        block_size: Draws per block for blocking. Defaults to roughly 32
            blocks per chain. Choose blocks longer than the correlation time.

    Returns:
        Moments, standard error, split R-hat, integrated autocorrelation
        time and effective sample size. The time convention is 0.5 for
        independent observations. With fewer than four draws per chain
        the FFT path reports the descriptive error and an undefined time.
        Constant data have zero error and undefined normalized correlation.
    """
    matrix = as_chain_matrix(values, chain_axis=chain_axis)
    if method not in ("auto", "fft", "blocking", "iid"):
        raise NeuralqxValueError("method must be 'auto', 'fft', 'blocking' or 'iid'.")
    if max_lag is not None:
        _validate_lag(max_lag)
        if max_lag == 0 or method not in ("auto", "fft"):
            raise NeuralqxValueError(
                "max_lag must be positive and requires FFT estimation."
            )
    if block_size is not None and (
        method != "blocking"
        or isinstance(block_size, bool)
        or not isinstance(block_size, int)
        or block_size < 1
    ):
        raise NeuralqxValueError("block_size must be a positive integer for blocking.")
    if method == "auto" and (matrix.shape[0] == 1 or max_lag is not None):
        method = "fft"
    return _statistics_from_matrix(
        matrix, method=method, max_lag=max_lag, block_size=block_size
    )


@partial(jax.jit, static_argnames=("method", "max_lag", "block_size"))
def _statistics_from_matrix(matrix, *, method, max_lag, block_size):
    chains, length = matrix.shape
    if not length or not chains:
        if method == "blocking":
            raise NeuralqxValueError("Blocking requires at least two complete blocks.")
        return OnlineStats.empty(chains, matrix.dtype, max_lag=0).to_stats()

    # Each chain uses a local origin. Center before reducing to avoid
    # losing small variations on a large background. The first collective
    # only needs an approximate mean, the next combines scalar residuals.
    values = matrix.astype(_moment_dtype(matrix))
    origin = values[:, 0]
    shifted = values - origin[:, None]
    offsets = jnp.mean(shifted, axis=1)
    within = jnp.mean(jnp.abs(shifted - offsets[:, None]) ** 2)
    if chains == 1:
        mean = (origin + offsets)[0]
        centered = shifted - offsets[:, None]
        variance = within
        error = jnp.sqrt(variance / length)
        tau = jnp.asarray(jnp.nan, variance.dtype)
    else:
        approx = jnp.mean(origin + offsets)
        residual = (origin - approx) + offsets
        adjustment = jnp.mean(residual)
        mean = approx + adjustment
        between = jnp.maximum(
            jnp.mean(jnp.abs(residual) ** 2) - jnp.abs(adjustment) ** 2, 0
        )
        variance = within + between
        error = jnp.sqrt(between / chains)
        tau = jnp.where(
            (variance > 0) & (between > 0),
            length * between / jnp.where(variance > 0, 2 * variance, 1),
            jnp.nan,
        )
        # Fusing this translation into optional lag or block calculations
        # removes the residual DC component without another global mean.
        centered = (values - approx) - adjustment

    stats = Stats(
        mean=mean,
        variance=variance,
        error_of_mean=error,
        n_samples=jnp.asarray(matrix.size),
        tau_int=tau,
        r_hat=split_r_hat(matrix, variance),
    )
    if method == "fft":
        return _fft_stats(centered, stats, max_lag)
    if method == "blocking":
        return _blocking_stats(centered, stats, block_size or max(1, length // 32))
    if method == "iid":
        return stats.replace(
            error_of_mean=jnp.sqrt(stats.variance / jnp.maximum(matrix.size, 1)),
            tau_int=jnp.where(stats.variance > 0, 0.5, jnp.nan),
        )
    return stats


__all__ = ["statistics"]
