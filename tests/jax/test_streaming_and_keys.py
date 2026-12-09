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


"""Verify numerical results at chunk boundaries, including reverse-mode padding."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.jax.random import as_prng_key
from neuralqx.jax.random import split_key
from neuralqx.jax.streaming import apply_batched
from neuralqx.jax.streaming import apply_connected
from neuralqx.jax.streaming import stream_flattened_kernel
from neuralqx.jax.vectorization import vmap_connected_kernel


def connections(row):
    return jnp.stack([row, row[::-1]]), jnp.stack([row[0] + 1j * row[-1], -row[-1]])


@pytest.mark.jaxjit
@pytest.mark.parametrize("rows", [0, 1, 3, 5, 6])
@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_vectorized_and_streamed_connectivity_match_individual_physical_rows(
    rows, chunk
):
    x = np.arange(rows * 4, dtype=np.int32).reshape(rows, 4)
    reference_states = np.stack((x, x[:, ::-1]), axis=1)
    reference_mels = np.stack((x[:, 0] + 1j * x[:, -1], -x[:, -1]), axis=1)
    dtype = jnp.asarray(1j).dtype

    def batch(s):
        return vmap_connected_kernel(connections, s)

    for xp, mels in (
        jax.jit(batch)(x),
        jax.jit(
            lambda s: stream_flattened_kernel(
                batch, s, chunk_size=chunk, max_conn_size=2, matrix_element_dtype=dtype
            )
        )(x),
    ):
        np.testing.assert_array_equal(xp, reference_states)
        np.testing.assert_array_equal(mels, reference_mels)
        assert xp.dtype == x.dtype and mels.dtype == dtype


@pytest.mark.jaxjit
@pytest.mark.parametrize("rows,chunk", [(0, 3), (2, None), (6, 3), (7, 3), (3, 17)])
def test_padding_has_zero_weight_in_parameter_and_input_derivatives(rows, chunk):
    x = np.arange(rows * 3).reshape(rows, 3) / 10
    p = np.array([0.4, -0.8, 0.3])

    def model(p, x):
        z = x @ p
        return jnp.stack((jnp.sin(z), z**2), axis=-1)

    def f(p, x):
        return apply_batched(model, p, x, chunk_size=chunk)

    vals, (dp, dx) = jax.jit(
        jax.value_and_grad(lambda p, x: f(p, x).sum(), argnums=(0, 1))
    )(p, x)
    z = x @ p
    weights = np.cos(z) + 2 * z
    np.testing.assert_allclose(vals, (np.sin(z) + z**2).sum(), atol=2e-6)
    np.testing.assert_allclose(dp, x.T @ weights, atol=2e-6)
    np.testing.assert_allclose(dx, weights[:, None] * p, atol=4e-7)


def test_connected_evaluation_obeys_owner_order_and_both_callable_conventions():
    class Linear:
        def __call__(self, p, x):
            return x @ p

        def connected_log_value(self, p, sources, targets, owners, *, chunk_size):
            assert chunk_size == 2
            origin = sources[owners]
            return self(p, origin) + self(p, targets - origin)

    model = Linear()
    src = jnp.array([[2.0, 4.0], [1.0, -2.0]])
    targets = jnp.array([[3.0, 1.0], [2.0, 7.0], [8.0, 4.0]])
    p = jnp.array([0.6, -1.2])
    for fn in (model, model.__call__):
        y = apply_connected(fn, p, src, targets, jnp.array([1, 0, 1]), chunk_size=2)
        np.testing.assert_allclose(y, np.asarray(targets) @ np.asarray(p), atol=5e-7)


@pytest.mark.jaxjit
@pytest.mark.parametrize("shape", [(5,), (6, 2, 3), (5, 2, 3)])
def test_chunking_only_partitions_the_leading_axis_of_scalar_and_tensor_examples(shape):
    x = np.arange(np.prod(shape), dtype=np.float32).reshape(shape) / 11

    def model(p, batch):
        return jnp.tanh(p * batch)

    def run(p, batch):
        return apply_batched(model, p, batch, chunk_size=2)

    value, tangent = jax.jit(
        lambda p: jax.jvp(lambda q: run(q, x), (p,), (jnp.ones_like(p),))
    )(0.3)
    expected = np.tanh(0.3 * x)
    np.testing.assert_allclose(value, expected, atol=3e-7)
    np.testing.assert_allclose(tangent, x * (1 - expected**2), atol=1e-6)


def test_invalid_chunk_shapes_and_sizes_are_reported_before_execution():
    x = jnp.ones((4, 2))
    with pytest.raises(ValueError, match="chunk_size"):
        apply_batched(None, None, x, chunk_size=0)
    for inputs, chunk, size in ((x[0], 1, 2), (x, -1, 2), (x, 1, 0)):
        with pytest.raises(ValueError):
            stream_flattened_kernel(
                None,
                inputs,
                chunk_size=chunk,
                max_conn_size=size,
                matrix_element_dtype=float,
            )
    with pytest.raises(ValueError, match="rank-2"):
        vmap_connected_kernel(connections, x[0])


@pytest.mark.parametrize(
    "kind",
    [
        "default",
        "python",
        "numpy_int",
        "numpy_scalar",
        "numpy_words",
        "list",
        "typed",
        "legacy",
        "jax_scalar",
    ],
)
def test_keys_replay_the_same_stream_for_all_seed_representations(kind):
    seed = 0 if kind == "default" else 137
    raw = jax.random.PRNGKey(seed)
    value = {
        "default": None,
        "python": seed,
        "numpy_int": np.int32(seed),
        "numpy_scalar": np.array(seed),
        "numpy_words": np.asarray(raw),
        "list": list(np.asarray(raw)),
        "typed": jax.random.key(seed),
        "legacy": raw,
        "jax_scalar": jnp.asarray(seed),
    }[kind]
    expected = jax.random.split(jax.random.key(seed), 5)
    np.testing.assert_array_equal(
        jax.random.key_data(as_prng_key(value)), jax.random.key_data(raw)
    )
    draws = jax.random.key_data(split_key(value, 5))
    np.testing.assert_array_equal(draws, jax.random.key_data(expected))
    assert np.unique(draws, axis=0).shape[0] == 5


@pytest.mark.jaxjit
def test_compiled_scalar_seed_splits_independent_streams_under_vmap():
    seeds = jnp.arange(4, dtype=jnp.int32)
    actual = jax.jit(jax.vmap(lambda s: jax.random.key_data(split_key(s, 3))))(seeds)
    expected = jax.vmap(
        lambda s: jax.random.key_data(jax.random.split(jax.random.key(s), 3))
    )(seeds)
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.jaxjit
def test_device_resident_seed_and_padded_model_gradient_need_no_implicit_host_transfers():
    seed = jax.device_put(np.int32(23))
    x = jax.device_put(np.arange(20, dtype=np.float32).reshape(5, 2, 2) / 8)
    coefficient = jax.device_put(np.float32(0.5))

    @jax.jit
    def evaluate(seed, p, x):
        keys = split_key(seed, 2)

        def loss(q):
            return apply_batched(jnp.multiply, q, x, chunk_size=2).sum()

        return jax.random.key_data(keys), jax.value_and_grad(loss)(p)

    with jax.transfer_guard("disallow"):
        keys, (value, derivative) = jax.block_until_ready(
            evaluate(seed, coefficient, x)
        )
    np.testing.assert_array_equal(
        keys, jax.random.key_data(jax.random.split(jax.random.key(23)))
    )
    np.testing.assert_allclose(value, 0.5 * np.asarray(x).sum())
    np.testing.assert_allclose(derivative, np.asarray(x).sum())
