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


"""Numerics and execution invariants for device-side connection selection."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.jax.streaming.connections import _map_live_tiles
from neuralqx.jax.streaming.connections import _padding_matches
from neuralqx.jax.streaming.connections import _partition
from neuralqx.jax.streaming.connections import padded_log_values
from neuralqx.vqs.estimators.kernels import discrete_operator_local_values
from neuralqx.vqs.estimators.kernels import local_values_from_connections
from neuralqx.vqs.estimators.kernels import local_values_from_operator_terms

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("n", [1, 2, 4, 7, 9, 15, 16, 23, 31])
def test_every_partial_group_and_tile_preserves_live_order(n):
    tile = 7
    slots = n * tile
    order = np.random.default_rng(n).permutation(slots)

    @jax.jit
    def run(active):
        positions, ranks = _partition(active, slots)
        # Nonzero outputs reveal exactly which tiles were evaluated, even
        # when the last partial group starts at the end of the buffer.
        values = _map_live_tiles(
            lambda indices: indices + 1,
            positions.reshape((n, tile)),
            jnp.sum(active, dtype=jnp.int32),
            frozenset(),
        )
        return positions, ranks, values.reshape(-1)

    # Map on device so the exhaustive check requires just one host transfer.
    masks = order[None, :] < np.arange(slots + 1)[:, None]
    results = jax.jit(lambda m: jax.lax.map(run, m))(jnp.asarray(masks))
    for count, (positions, ranks, values) in enumerate(
        zip(*map(np.asarray, results), strict=True)
    ):
        active = masks[count]
        np.testing.assert_array_equal(positions[:count], np.flatnonzero(active))
        np.testing.assert_array_equal(positions[ranks], np.arange(slots))
        end = ((count + tile - 1) // tile) * tile
        np.testing.assert_array_equal(values[:end], positions[:end] + 1)
        np.testing.assert_array_equal(values[end:], 0)


class _Precomputed:
    def __init__(self, targets, mels):
        self.hilbert = SimpleNamespace(size=targets.shape[-1])
        self.targets = targets
        self.mels = mels

    def get_conn_padded(self, samples, **kwargs):
        return self.targets, self.mels


def _model(p, x):
    return jnp.tanh(x @ p).sum(-1)


def test_eager_dispatch_never_reads_a_count_or_retraces_at_capacity_boundaries():
    rng = np.random.default_rng(42)
    b, k, n = 29, 37, 5
    x = rng.normal(size=(b, n)).astype(np.float32)
    y = rng.normal(size=(b, k, n)).astype(np.float32)
    p = rng.normal(size=(n, 9)).astype(np.float32) * 0.02
    samples, params = jax.device_put((x, p))
    order = rng.permutation(b * k).reshape(b, k)
    ratios = np.exp(np.tanh(y @ p).sum(-1) - np.tanh(x @ p).sum(-1)[:, None])

    def evaluate(op):
        return discrete_operator_local_values(
            _model,
            params,
            samples,
            op,
            chunk_size=61,
            operator_streaming=False,
            operator_streaming_chunk_size=None,
        )

    evaluate(_Precomputed(*jax.device_put((y, np.ones((b, k), np.float32)))))
    for count in (0, 1, 60, 61, 62, 511, 512, 513, b * k - 1, b * k):
        active = order < count
        padded = np.where(active[..., None], y, np.float32(np.nan))
        op = _Precomputed(*jax.device_put((padded, active.astype(np.float32))))
        with jax.no_tracing(), jax.transfer_guard_device_to_host("disallow_explicit"):
            actual = evaluate(op)
        np.testing.assert_allclose(
            actual, np.sum(active * ratios, -1), rtol=3e-6, atol=2e-6
        )


class _OwnerAware:
    def __call__(self, p, x):
        return (p[0] + 1j * p[1]) * jnp.log(x[..., 1]) + p[2] * jnp.sin(x[..., 0])

    def connected_log_value(self, p, sources, targets, owners, *, chunk_size):
        # The first label is unchanged by this particular action. A wrong
        # source offset, including on the second term, invalidates the call.
        same = sources[owners, 0] == targets[:, 0]
        return self(p, jnp.where(same[:, None], targets, jnp.nan))


@pytest.mark.parametrize("chunk", [None, 13, 4096])
def test_complex_connected_updates_match_dense_jvp_vjp_and_curvature(chunk):
    rng = np.random.default_rng(731)
    x = np.arange(1, 23, dtype=np.float32).reshape(11, 2)
    y = np.broadcast_to(x[None, :, None], (3, 11, 17, 2)).copy()
    y[..., 1] = rng.uniform(0.1, 2.0, y.shape[:-1])
    z = rng.normal(size=y.shape[:-1]) + 1j * rng.normal(size=y.shape[:-1])
    z[rng.random(size=z.shape) < 0.7] = 0
    z[:, 2] = 0
    z[0, 0, 0] = 0
    z[-1, -1, -1] = 0.3j
    inputs, targets, mels = jax.device_put((x, y, z.astype(np.complex64)))
    invalid = jnp.where((mels != 0)[..., None], targets, jnp.nan)
    p = jnp.array([0.11, 0.15, -0.02], dtype=jnp.float32)
    dp = jnp.array([-0.7, 0.5, 0.8], dtype=jnp.float32)
    model = _OwnerAware()

    def actual(w):
        return local_values_from_operator_terms(
            model, w, inputs, invalid, mels, chunk_size=chunk
        )

    def reference(w):
        ratios = jnp.exp(model(w, targets) - model(w, inputs)[None, :, None])
        return (mels * ratios).sum(-1).sum(0)

    def derivatives(fn):
        def objective(w):
            values = fn(w)
            return jnp.mean(jnp.abs(values) ** 2)

        return jax.jvp(fn, (p,), (dp,)), jax.jvp(jax.grad(objective), (p,), (dp,))

    for got, expected in zip(
        jax.tree.leaves(derivatives(actual)),
        jax.tree.leaves(derivatives(reference)),
        strict=True,
    ):
        np.testing.assert_allclose(got, expected, rtol=5e-5, atol=2e-4)


@pytest.mark.parametrize("chunk,features", [(43, 1), (28, 1), (28, 7), (None, 7)])
def test_nearly_full_invalid_padding_is_never_passed_to_the_network(chunk, features):
    # Keep both log values and their differences of order one. This test
    # isolates invalid padding from cancellation in the FP32 parameter sum.
    x = jnp.linspace(0.25, 2.0, 28 * features, dtype=jnp.float32).reshape(-1, features)
    y = jnp.broadcast_to(x[:, None], (len(x), 19, features)) + 1
    mels = jnp.ones(y.shape[:2], dtype=jnp.float32).at[0, 0].set(0)

    def model(p, z):
        return p * jnp.log(z).mean(-1)

    def rows(p, targets, weights):
        return local_values_from_connections(
            model, p, x, targets, weights, chunk_size=chunk, local=True
        )

    # Compare each row before a second reduction across the batch. XLA may
    # reassociate the two FP32 sums, changing their cumulative rounding.
    delta = np.log1p(1 / np.asarray(x, dtype=np.float64)).mean(-1)
    expected = np.asarray(mels).sum(-1) * np.exp(0.25 * delta)
    forward = jax.jit(rows)
    gradient = jax.jit(
        jax.grad(lambda p, targets, weights: rows(p, targets, weights).sum())
    )
    for filler in (x[0], -1.0, jnp.nan, jnp.inf):
        targets = y.at[0, 0].set(filler)
        np.testing.assert_allclose(forward(0.25, targets, mels), expected, rtol=2e-6)
        np.testing.assert_allclose(
            gradient(0.25, targets, mels), expected @ delta, rtol=3e-6
        )
    # NaN matrix elements are active and must propagate.
    assert jnp.isnan(forward(0.25, y, mels.at[0, 0].set(jnp.nan))[0])


def test_unbounded_derivative_keeps_parameters_captured_by_the_model():
    x = jnp.arange(12, dtype=jnp.float32).reshape(6, 2)
    y = jnp.broadcast_to(x[:, None], (6, 6, 2)) + 1
    mels = jnp.eye(6, dtype=x.dtype)

    def loss(p):
        def model(_, states):
            return p * states[:, 0]

        return local_values_from_connections(
            model, (), x, y, mels, chunk_size=None, local=True
        ).sum()

    expected = 6 * np.exp(0.1)
    for run in (jax.value_and_grad(loss), jax.jit(jax.value_and_grad(loss))):
        np.testing.assert_allclose(run(0.1), (expected, expected), rtol=2e-6)


def test_padding_check_covers_multiple_holes_in_one_row_of_a_later_term():
    # The final hole of every row matches the source. Earlier holes in
    # the same row must still be inspected before trusting the whole batch.
    x = jnp.arange(1, 81, dtype=jnp.float32).reshape(10, 8)
    mels = jnp.ones((2, 10, 24), dtype=x.dtype)
    mels = mels.at[0, 4, 7].set(0).at[1, 6, 2:5].set(0)
    targets = jnp.where(mels[..., None] != 0, x[:, None, :] + 1, x[:, None, :])

    def model(p, z):
        return p * jnp.log(z).mean(axis=-1)

    @jax.jit
    def evaluate(y, m):
        certified = _padding_matches(
            x, y, m != 0, jnp.count_nonzero(m), 60, frozenset()
        )
        values = local_values_from_operator_terms(model, 0.25, x, y, m, chunk_size=None)
        return certified, values

    delta = np.log1p(1 / np.asarray(x, dtype=np.float64)).mean(-1)
    expected = np.asarray(mels).sum(axis=(0, 2)) * np.exp(0.25 * delta)
    for data, valid in ((targets, True), (targets.at[1, 6, 2:4].set(jnp.nan), False)):
        certified, values = evaluate(data, mels)
        assert bool(certified) is valid
        np.testing.assert_allclose(values, expected, rtol=2e-6)


def test_connection_shapes_and_chunk_bounds_are_checked_before_selection():
    x = jnp.ones((4, 3))
    y = jnp.ones((4, 7, 3))
    mels = jnp.ones((4, 7))
    with pytest.raises(ValueError, match="slots"):
        padded_log_values(_model, None, x, y, mels.T, chunk_size=4)
    with pytest.raises(ValueError, match="positive"):
        padded_log_values(_model, None, x, y, mels, chunk_size=0)
