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


"""Exact amplitude, symmetry, sampling and differentiation contracts for each model."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from neuralqx import nn

from .reference import MODELS
from .reference import basis
from .reference import directions
from .reference import evaluate
from .reference import make_model
from .reference import parameters
from .reference import shifted


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("complex_output", [False, True])
@pytest.mark.parametrize("shape", [(), (5,), (2, 3)])
@pytest.mark.jaxjit
def test_forward_on_arbitrary_batch_dimensions(kind, complex_output, shape):
    model = make_model(kind, complex_output=complex_output)
    x = np.random.default_rng(42).integers(0, 2, size=(*shape, 4), dtype=np.int32)
    expected = evaluate(kind, parameters(model), x)
    for result in (model(jnp.asarray(x)), jax.jit(model.__call__)(x)):
        assert result.shape == shape and np.iscomplexobj(result) == complex_output
        np.testing.assert_allclose(result, expected, rtol=3e-5, atol=1e-6)


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("channel", ["magnitude", "phase"])
@pytest.mark.jaxjit
def test_parameter_derivative_matches_independent_perturbed_wavefunctions(
    kind, channel
):
    model = make_model(kind)
    x = basis(4)[[0, 3, 7, 12, 15]]
    weights = np.array([-0.31, 0.7, 0.42, -0.22, 0.13])
    graph, params, other = nnx.split(model, nnx.Param, ...)
    p = parameters(model)
    d = directions(p)
    state = nnx.state(make_model(kind), nnx.Param)
    nnx.replace_by_pure_dict(state, d)

    def value(q):
        y = nnx.merge(graph, q, other)(x)
        return jnp.dot(
            jnp.asarray(weights), y.real if channel == "magnitude" else y.imag
        )

    actual = jax.jit(lambda q, v: jax.jvp(value, (q,), (v,))[1])(params, state)

    def oracle(eps):
        y = evaluate(kind, shifted(p, d, eps), x)
        return weights @ (y.real if channel == "magnitude" else y.imag)

    np.testing.assert_allclose(
        actual, (oracle(2e-4) - oracle(-2e-4)) / 4e-4, rtol=4e-4, atol=2e-6
    )


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("chunk", [None, 1, 3, 19])
@pytest.mark.jaxjit
def test_connections_match_every_target_with_sparse_and_dense_changes(kind, chunk):
    n = 16
    model = make_model(kind, sites=n)
    rng = np.random.default_rng(5)
    sources = rng.integers(0, 2, (4, n), dtype=np.int32)
    owners = np.array([3, 1, 3, 0, 2, 2, 1])
    targets = sources[owners].copy()
    targets[1, -1] ^= 1
    targets[2, 0] ^= 1
    targets[3, 1:7] ^= 1
    targets[4, -3:] ^= 1
    targets[5, [0, -1]] ^= 1
    actual = jax.jit(
        lambda a, b, o: model.connected_log_value(a, b, o, chunk_size=chunk)
    )(sources, targets, owners)
    np.testing.assert_allclose(
        actual, evaluate(kind, parameters(model), targets), atol=3e-6, rtol=2e-5
    )


@pytest.mark.parametrize("phase", [True, False])
@pytest.mark.installed_wheel
def test_autoregressive_born_normalization_conditionals_and_direct_samples(phase):
    m = make_model("rnn", complex_output=phase)
    states = basis(4)
    prob = np.exp(2 * evaluate("rnn", parameters(m), states).real)
    np.testing.assert_allclose(np.exp(2 * np.asarray(m(states)).real), prob, atol=1e-7)
    np.testing.assert_allclose(prob.sum(), 1, atol=1e-7)
    key = jax.random.key(42)
    draws = jax.jit(lambda k: m.sample(k, 8192))(key)
    counts = np.bincount(np.asarray(draws) @ np.array([8, 4, 2, 1]), minlength=16)
    np.testing.assert_array_less(
        abs(counts - 8192 * prob), 7 * np.sqrt(8192 * prob * (1 - prob)) + 1
    )
    np.testing.assert_array_equal(draws, m.sample(key, 8192))
    assert np.isneginf(np.real(m(jnp.array([0, 2, 0, 0]))))


def test_cnn_periodic_lattice_translation_and_gnn_isolated_node_relabelling():
    x = jnp.array([[1.0, -2.0, 0.7, 0.3, 1.1, -0.4]])
    cnn = nn.CNN((2, 3), (4,), activation="tanh", rngs=118)
    np.testing.assert_allclose(
        cnn(x), cnn(jnp.roll(x.reshape(1, 2, 3), 1, axis=-1).reshape(1, 6)), atol=1e-6
    )
    edges = [(0, 2), (1, 2), (2, 3), (2, 3)]
    order = np.array([2, 4, 1, 0, 5, 3])
    g = nn.GNN(6, edges, node_embeddings=False, directed=True, width=4, rngs=71)
    other = nn.GNN(
        6,
        [(order[a], order[b]) for a, b in edges],
        node_embeddings=False,
        directed=True,
        width=4,
        rngs=71,
    )
    np.testing.assert_allclose(g(x), other(x[:, np.argsort(order)]), atol=1e-7)
