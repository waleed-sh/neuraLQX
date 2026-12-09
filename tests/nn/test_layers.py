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


"""Layer contracts for NNX and the Linen bridge, including optimized convolutions."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx import nn
from neuralqx.nn import layers
from neuralqx.nn.utils.convolution import conv1d

from .layer_reference import LAYERS
from .layer_reference import layer_case
from .reference import parameters
from .reference import periodic_convolution


@pytest.mark.parametrize("name", LAYERS)
@pytest.mark.parametrize("compiled", [False, True])
def test_layer_contract_on_batched_inputs(name, compiled):
    m, args, expected = layer_case(name)
    fn = jax.jit(m.__call__) if compiled else m
    np.testing.assert_allclose(
        fn(*map(jnp.asarray, args)),
        expected(parameters(m), *args),
        rtol=6e-5,
        atol=2e-5,
    )


@pytest.mark.parametrize("padding", ["VALID", "CIRCULAR"])
@pytest.mark.parametrize("length,width", [(7, 1), (8, 3), (7, 4), (256, 3)])
@pytest.mark.parametrize("bias", [False, True])
def test_convolution_with_asymmetric_kernels_impulses_and_leading_batches(
    padding, length, width, bias
):
    x = np.random.default_rng(39).normal(size=(2, 2, length, 2)).astype(np.float32)
    k = np.arange(width * 2 * 3, dtype=np.float32).reshape(width, 2, 3) / 9
    b = np.array([0.1, -0.3, 1]) if bias else None
    if padding == "CIRCULAR":
        expected = periodic_convolution(x, k, 0 if b is None else b)
    else:
        expected = sum(
            x[..., i : i + length - width + 1, :] @ k[i] for i in range(width)
        ) + (0 if b is None else b)
    actual = jax.jit(
        lambda y: conv1d(
            y,
            jnp.asarray(k),
            None if b is None else jnp.asarray(b, dtype=y.dtype),
            padding=padding,
        )
    )(x)
    np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
    layer = layers.Conv(2, 3, (width,), padding=padding, use_bias=bias, rngs=28)
    layer.kernel[...] = k
    if bias:
        layer.bias[...] = jnp.asarray(b, jnp.float32)
    np.testing.assert_allclose(layer(jnp.asarray(x)), expected, rtol=3e-5, atol=2e-5)


def test_sparse_affine_delta_sums_repeated_site_updates():
    model = layers.Linear(4, 5, rngs=72)
    x = np.array([[0.2, 0, 0.7, -0.5], [-1, 0.5, 0, 0.7]], np.float32)
    ids = np.array([[1, 1, 3], [0, 2, 2]])
    delta = np.array([[0.3, -0.4, 0.1], [0.2, -0.8, 0.4]], np.float32)
    y = x.copy()
    for i in range(len(x)):
        np.add.at(y[i], ids[i], delta[i])
    np.testing.assert_allclose(
        model.sparse_delta(ids, delta), model(y) - model(x), atol=1e-6
    )


@pytest.mark.parametrize(
    "name,args,shape",
    [
        ("Linear", (4, 3), (2, 4)),
        ("Dense", (4, 3), (2, 4)),
        ("Conv", (4, 3, (3,)), (2, 5, 4)),
        ("Embed", (6, 4), (2, 3)),
        ("LayerNorm", (4,), (2, 4)),
        ("RMSNorm", (4,), (2, 4)),
        ("Activation", ("tanh",), (2, 4)),
        ("GraphConv", (4, 4), (2, 3, 4)),
    ],
)
def test_linen_layer_uses_portable_variables_and_preserves_batch_mapping(
    name, args, shape
):
    layer = getattr(layers.linen, name)(*args)
    x = jnp.arange(np.prod(shape)).reshape(shape)
    x = x % 6 if name == "Embed" else x.astype(jnp.float32) / 5
    extra = (
        (jnp.array([0, 1]), jnp.array([1, 2]), jnp.ones(3))
        if name == "GraphConv"
        else ()
    )
    variables = layer.init(jax.random.key(42), x, *extra)
    y = layer.apply(variables, x, *extra)
    pieces = jax.vmap(lambda row: layer.apply(variables, row, *extra))(x)
    np.testing.assert_allclose(y, pieces, atol=1e-6)
    if name == "Activation":
        np.testing.assert_allclose(y, np.tanh(x), atol=2e-7)
    else:
        assert jax.tree.leaves(variables["params"])


def test_bridge_rejects_instances_and_rngs_owned_by_linen_init():
    with pytest.raises(TypeError):
        nn.to_linen(layers.Linear(2, 4, rngs=0))
    with pytest.raises(ValueError):
        nn.to_linen(layers.Linear, 2, 4, rngs=2)
    with pytest.raises(ValueError):
        conv1d(jnp.ones((4, 1)), jnp.ones((1, 1, 1)), None, padding="SAME")
