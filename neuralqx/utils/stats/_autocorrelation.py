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


"""Device-side autocovariances for finite chains and bounded-memory streams."""

from functools import lru_cache
from typing import NamedTuple

import jax.numpy as jnp
from jax.experimental.custom_partitioning import custom_partitioning

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.utils.errors import NeuralqxValueError


def _validate_lag(lag):
    if isinstance(lag, bool) or not isinstance(lag, int) or lag < 0:
        raise NeuralqxValueError("max_lag must be a nonnegative integer or None.")


def _fft_products(left, *other):
    if left.size == left.shape[-1]:
        return _native_products(left, *other)
    return jax.lax.platform_dependent(
        left, *other, cpu=_cpu_products, default=_native_products
    )


def _cpu_products(*operands):
    # A threaded CPU FFT can switch between scalar and SIMD transforms
    # according to its run-time task partition. Fix the transform shape
    # per chain on CPU only. GPUs keep their native batched FFT kernels.
    shape = operands[0].shape
    rows = tuple(x.reshape((-1, shape[-1])) for x in operands)
    return jax.lax.map(lambda inputs: _native_products(*inputs), rows).reshape(shape)


def _native_products(left, *other):
    if jnp.iscomplexobj(left):
        forward, inverse = jnp.fft.fft, jnp.fft.ifft
    else:
        forward, inverse = jnp.fft.rfft, jnp.fft.irfft
    a = forward(left)
    b = forward(other[0]) if other else a
    return inverse(jnp.conj(a) * b, n=left.shape[-1]).real


@lru_cache(maxsize=2)
def _partitioned_products(cross):
    # XLA can replicate even the batch dimensions of a native FFT. Each
    # transform needs the entire time axis but no data from another chain.
    # Preserve the input partition on every leading (including vmap) axis.
    def infer(mesh, args, result):
        spec = tuple(args[0].sharding.spec)[: args[0].ndim - 1]
        return NamedSharding(mesh, P(*spec))

    def partition(mesh, args, result):
        layout = infer(mesh, args, result)
        return mesh, _fft_products, layout, (layout,) * len(args)

    kernel = custom_partitioning(_fft_products)
    kernel.def_partition(
        partition=partition,
        infer_sharding_from_operands=infer,
        sharding_rule="... t, ... t -> ... t" if cross else "... t -> ... t",
        need_replication_factors=("t",),
    )

    @jax.custom_batching.custom_vmap
    def batched(*args):
        return kernel(*args)

    @batched.def_vmap
    def batch(size, mapped, *args):
        operands = [
            x if active else jnp.broadcast_to(x, (size, *x.shape))
            for x, active in zip(args, mapped, strict=True)
        ]
        return batched(*operands), True

    # custom_partitioning itself has no batching or differentiation rules.
    # Delegate differentiated calls to the native, differentiable FFT.
    result = jax.custom_jvp(batched)
    result.defjvp(lambda primals, tangents: jax.jvp(_fft_products, primals, tangents))
    return result


def _correlation(left, right, length, lag):
    # The right input has only its last batch_size entries nonzero. Padding
    # to batch_size + lag prevents circular pairs at every requested lag.
    size = 1 << (length - 1).bit_length()
    args = (left,) if right is left else (left, right)
    padded = [jnp.pad(x, ((0, 0), (0, size - x.shape[1]))) for x in args]
    kernel = _fft_products
    if left.shape[0] > 1 and jax.device_count() > 1:
        kernel = _partitioned_products(right is not left)
    return kernel(*padded)[:, : lag + 1]


def _tau_from_sums(products, length):
    """Geyer's initial monotone sequence in the half-time convention."""
    # Form adjacent pairs starting with lags (0, 1). A cumulative minimum
    # followed by clipping stops at the first nonpositive pair without a
    # data-dependent slice or a synchronization with Python.
    end = products.size // 2 * 2
    pairs = products[:end].reshape((-1, 2)).sum(axis=1)
    pairs = jnp.where(2 * jnp.arange(len(pairs)) + 1 < length, pairs, 0)
    monotone = jnp.maximum(jax.lax.cummin(pairs, axis=0), 0)
    zero = products[0]
    tau = jnp.sum(monotone) / jnp.where(zero > 0, zero, 1) - 0.5
    # A finite chain can yield a nonpositive estimate for strongly
    # antithetic samples. Never report a spurious zero standard error.
    return jnp.where((length >= 4) & (zero > 0) & (tau > 0), tau, jnp.nan)


def _with_tau(stats, tau, length):
    variance = stats.variance
    tau = jnp.where(variance > 0, tau, jnp.nan)
    error = jnp.sqrt(2 * tau * variance / jnp.maximum(stats.n_samples, 1))
    # With fewer than two lag pairs retain the descriptive short-batch
    # error and leave tau and ESS undefined. Constant observables have no
    # normalized autocorrelation but do have zero empirical variance.
    error = jnp.where(length < 4, stats.error_of_mean, error)
    error = jnp.where(variance == 0, 0, error)
    return stats.replace(error_of_mean=error, tau_int=tau)


def _fft_stats(centered, stats, max_lag):
    count = centered.shape[1]
    if count < 4:
        return stats.replace(tau_int=jnp.asarray(jnp.nan, stats.variance.dtype))
    lag = count - 1 if max_lag is None else min(max_lag, count - 1)
    # Never flatten the chain axis into time. A sample shard can compute
    # its own FFTs before combining just the sums at the requested lags.
    autocov = _correlation(centered, centered, count + lag, lag)
    tau = _tau_from_sums(jnp.sum(autocov, axis=0), count)
    return _with_tau(stats, tau, count)


def _blocking_stats(matrix, stats, size):
    chains, length = matrix.shape
    blocks = length // size
    if chains * blocks < 2:
        raise NeuralqxValueError("Blocking requires at least two complete blocks.")
    # Incomplete tails contribute to the mean and variance. Only the
    # equal-length complete blocks estimate the long-run variance.
    data = matrix[:, : blocks * size].reshape((chains, blocks, size))
    means = jnp.mean(data, axis=2)
    long_run = jnp.where(stats.variance == 0, 0, size * jnp.var(means, ddof=1))
    tau = jnp.where(
        stats.variance > 0,
        long_run / jnp.where(stats.variance > 0, 2 * stats.variance, 1),
        jnp.nan,
    )
    return stats.replace(
        error_of_mean=jnp.sqrt(long_run / stats.n_samples), tau_int=tau
    )


class _LagState(NamedTuple):
    origin: jax.Array
    total: jax.Array
    products: jax.Array
    head: jax.Array
    tail: jax.Array


def _empty_lags(chains, lag, dtype):
    if lag == 0:
        return None
    zeros = jnp.zeros((chains,), dtype)
    history = jnp.zeros((chains, lag), dtype)
    return _LagState(zeros, zeros, history.real, history, history)


def _update_lags(state, matrix, old_count):
    lag = state.tail.shape[1]
    batch = matrix.shape[1]
    # Subtract a fixed origin before accumulating raw products. This
    # preserves small fluctuations on top of a large common component.
    origin = jnp.where(old_count == 0, matrix[:, 0], state.origin)
    values = matrix - origin[:, None]
    window = jnp.concatenate((state.tail, values), axis=1)
    if batch <= 8:
        # A few draws need no FFT. Every new pair is owned exactly once
        # by its later endpoint, even across a batch boundary.
        products = sum(
            (jnp.conj(window[:, i : i + lag][:, ::-1]) * values[:, i : i + 1]).real
            for i in range(batch)
        )
    else:
        right = jnp.pad(values, ((0, 0), (lag, 0)))
        products = _correlation(window, right, batch + lag, lag)[:, 1:]
    positions = jnp.arange(lag)[None, :] - old_count[:, None]
    new_head = jnp.take_along_axis(values, jnp.clip(positions, 0, batch - 1), axis=1)
    head = jnp.where((positions >= 0) & (positions < batch), new_head, state.head)
    return _LagState(
        origin,
        state.total + values.sum(axis=1),
        state.products + products,
        head,
        window[:, -lag:],
    )


def _stream_stats(state, stats, counts, relative_mean):
    # Recenter each lag at the final global mean. In the two linear
    # cross terms, lag k omits the first k and last k draws respectively.
    lag = state.tail.shape[1]
    k = jnp.arange(1, lag + 1)
    edge = jnp.cumsum(state.head + state.tail[:, ::-1], axis=1)
    delta = relative_mean[:, None]
    linear = jnp.real(jnp.conj(delta) * (edge - 2 * state.total[:, None]))
    square = jnp.real(jnp.conj(delta) * delta)
    products = state.products + linear + (counts[:, None] - k) * square
    summed = jnp.sum(products, axis=0)
    zero = stats.variance * stats.n_samples
    sums = jnp.concatenate((zero[None], summed))
    length = stats.n_samples // len(counts)
    return _with_tau(stats, _tau_from_sums(sums, length), length)
