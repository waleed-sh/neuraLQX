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


"""Discrete alphabets, sparse updates, graph receptive fields and public input contracts."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx import nn
from neuralqx.nn.utils.connections import sparse_changes
from neuralqx.nn.utils.connections import validate_connections
from neuralqx.nn.utils.topology import connection_cones
from neuralqx.nn.utils.topology import graph_edges
from neuralqx.nn.utils.topology import mean_neighbors

from .reference import affine
from .reference import make_model
from .reference import parameters
from .reference import periodic_convolution


@pytest.mark.parametrize("labels", [(7, -2), (0.5, 1.5, -1.0), (9, 1, 7, 3, 5)])
@pytest.mark.parametrize("sites", [1, 3])
def test_arbitrary_unsorted_alphabets_have_unit_born_mass_and_zero_off_grid(
    labels, sites
):
    m = nn.AutoregressiveRNN(sites, 4, local_states=labels, rngs=83)
    x = np.array(list(product(sorted(labels), repeat=sites)))
    # Uniform phase at the first site. All later conditionals are normalized
    # independently for each prefix, including the last entry in an odd alphabet.
    p = np.asarray(np.exp(2 * jax.jit(m.__call__)(x).real)).reshape(
        (len(labels),) * sites
    )
    np.testing.assert_allclose(p.sum(), 1, atol=3e-7)
    np.testing.assert_allclose(
        p.reshape(len(labels), -1).sum(axis=1), 1 / len(labels), atol=2e-7
    )
    for invalid in [
        min(labels) - 1,
        max(labels) + 1,
        (min(labels) + sorted(labels)[1]) / 2,
        np.nan,
    ]:
        bad = x[[0, -1]].astype(float)
        bad[0, -1] = invalid
        observed = jax.jit(m.__call__)(bad)
        assert np.isneginf(observed[0].real) and np.isfinite(observed[1])
    draws = m.sample(jax.random.key(42), 64)
    assert np.isin(draws, labels).all()


@pytest.mark.parametrize(
    "labels", [(), [0], [[0, 1]], [1, 1], [0, np.nan], [0, np.inf], [0, 1j], ["a", "b"]]
)
def test_invalid_alphabets_cannot_define_a_probability_measure(labels):
    with pytest.raises(ValueError):
        nn.AutoregressiveRNN(2, 3, rngs=0, local_states=labels)


@pytest.mark.parametrize(
    "labels", [(1.0, 1.0 + 2.0**-26), (0.0, 1e150), (0, 2**32 + 7)]
)
def test_precision_cannot_alias_a_category_or_change_an_integer_label(labels):
    if not jax.config.x64_enabled:
        with pytest.raises(ValueError, match="local_states"):
            nn.AutoregressiveRNN(1, 2, local_states=labels, rngs=3)
        return
    m = nn.AutoregressiveRNN(1, 2, local_states=labels, rngs=3)
    np.testing.assert_array_equal(m.local_states[...], labels)
    np.testing.assert_allclose(
        np.exp(2 * m(np.asarray(labels)[:, None]).real), [0.5, 0.5], atol=2e-7
    )


def test_floating_alphabet_allows_rounding_when_the_categories_remain_distinct():
    m = nn.AutoregressiveRNN(1, 2, local_states=[0.1, 0.3, 0.2], rngs=3)
    values = m.local_states[...]
    np.testing.assert_allclose(values, [0.1, 0.2, 0.3], rtol=1e-7)
    np.testing.assert_allclose(np.exp(2 * m(values[:, None]).real).sum(), 1, atol=2e-7)


@pytest.mark.parametrize(
    "factory",
    [
        lambda: nn.MLP(2, (), rngs=0),
        lambda: nn.RBM(2, 4, input_scale=0, rngs=0),
        lambda: nn.MLP(3, input_scale=np.nan, rngs=0),
        lambda: nn.GNN(3, [], input_scale=np.inf, rngs=0),
        lambda: nn.CNN((), (2,), rngs=0),
        lambda: nn.CNN(4, (), rngs=0),
        lambda: nn.CNN(4, (3,), kernel_size=2, rngs=0),
        lambda: nn.Jastrow(False, rngs=0),
        lambda: nn.GNN(2.5, [], rngs=0),
        lambda: nn.RBM(0, 3, rngs=0),
        lambda: nn.MLP(2, dtype=jnp.int32, rngs=0),
        lambda: nn.CNN(2, param_dtype=jnp.int16, rngs=0),
        lambda: nn.MLP(2, param_dtype=jnp.complex64, dtype=jnp.float32, rngs=0),
        lambda: nn.AutoregressiveRNN(
            2, 3, param_dtype=jnp.complex64, dtype=jnp.complex64, rngs=0
        ),
    ],
)
def test_invalid_network_architecture_is_rejected_at_construction(factory):
    with pytest.raises(ValueError):
        factory()


@pytest.mark.parametrize(
    "mode,features,n,m,enabled",
    [
        ("off", 1000, 2, 6, False),
        ("on", 1, 2, 6, True),
        ("auto", 7, 2, 6, False),
        ("auto", 8, 2, 6, True),
        ("on", 16, 4, 4, False),
        ("auto", 16, 0, 0, False),
    ],
)
def test_connection_policy_declares_when_source_work_can_be_reused(
    mode, features, n, m, enabled
):
    p = nn.ConnectionPolicy(mode=mode, min_features=8)
    assert p.enabled(features, n, m) == enabled
    with pytest.raises(ValueError):
        nn.ConnectionPolicy(mode="maybe")


@pytest.mark.parametrize("kind", ["mlp", "rbm", "jastrow", "cnn", "gnn", "rnn"])
def test_empty_connected_batches_and_batch_axis_errors(kind):
    m = make_model(kind)
    x = jnp.empty((0, 4), jnp.int32)
    assert m.connected_log_value(
        x, x, jnp.empty((0,), jnp.int32), chunk_size=3
    ).shape == (0,)
    with pytest.raises(ValueError):
        m(jnp.ones((2, 3)))
    with pytest.raises(ValueError):
        m(jnp.asarray(0.2))


@pytest.mark.parametrize(
    "source,target,owner",
    [
        ((2, 3, 1), (3, 1), (3,)),
        ((2, 2), (3, 3), (3,)),
        ((2, 0), (2, 0), (2,)),
        ((0, 3), (1, 3), (1,)),
        ((2, 3), (3, 3), (2,)),
    ],
)
def test_invalid_connectivity_cannot_silently_change_the_batch(source, target, owner):
    with pytest.raises(ValueError):
        validate_connections(
            jnp.zeros(source), jnp.zeros(target), jnp.zeros(owner, dtype=int), 1
        )
    with pytest.raises(ValueError):
        validate_connections(
            jnp.ones((1, 2)), jnp.ones((1, 2)), jnp.zeros(1, dtype=float), 1
        )


@pytest.mark.parametrize("dtype", [jnp.bool_, jnp.uint8, jnp.int8])
def test_sparse_change_deltas_preserve_signed_physical_differences(dtype):
    x = jnp.array([[1, 0, 1, 0], [0, 1, 0, 1]], dtype=dtype)
    if dtype != jnp.bool_:
        x = x * (250 if dtype == jnp.uint8 else 120)
    ids = jnp.array([1, 0, 1])
    y = x[ids].at[0, 1].set(0).at[1, 2].set(0)
    sites, delta, overflow = jax.jit(lambda x, y, i: sparse_changes(x, y, i, 2))(
        x, y, ids
    )
    full = np.zeros_like(np.asarray(y), dtype=float)
    np.add.at(full, (np.arange(3)[:, None], np.asarray(sites)), np.asarray(delta))
    assert not overflow
    np.testing.assert_array_equal(
        full, np.asarray(y).astype(float) - np.asarray(x[ids]).astype(float)
    )


@pytest.mark.parametrize("edges", [[(-1, 0)], [(1, 3)], [(0, 1, 2)], [(1.2, 0)]])
def test_graph_rejects_ambiguous_neighborhoods(edges):
    with pytest.raises(ValueError):
        graph_edges(3, edges)


def test_graph_dependency_cones_match_explicit_message_propagation_and_budget():
    n = 20
    send, recv, inverse = graph_edges(
        n, [(0, 1), (1, 2), (2, 1), (1, 1), (0, 1)], directed=False
    )
    A = np.zeros((n, n))
    A[recv, send] = 1
    A /= np.maximum(1, A.sum(1, keepdims=True))
    signals = np.random.default_rng(98).normal(size=(n, 3)).astype(np.float32)
    np.testing.assert_allclose(
        mean_neighbors(jnp.asarray(signals), send, recv, inverse),
        A @ signals,
        atol=2e-7,
    )
    prev = [(v,) for v in range(n)]
    for ids, self_slots, weights in connection_cones(n, send, recv, 2):
        following = []
        for root, row in enumerate(ids):
            nodes = tuple(row[row >= 0])
            assert set(nodes) == set(prev[root]).union(
                *[set(np.where(A[:, i])[0]) for i in prev[root]]
            )
            for to, node in enumerate(nodes):
                expected = A[node, list(prev[root])]
                np.testing.assert_allclose(weights[root, to, : len(expected)], expected)
                assert self_slots[root, to] == (
                    prev[root].index(node) if node in prev[root] else -1
                )
            following.append(nodes)
        prev = following
    for budget in (1, 550):
        assert connection_cones(n, send, recv, 2, budget=budget) is None
    assert connection_cones(3, [], [], 2) is None


def test_two_dimensional_cnn_uses_periodic_contractions_along_both_physical_axes():
    m = nn.CNN((3, 4), (3, 4), activation="tanh", rngs=14)
    x = np.random.default_rng(79).normal(size=(5, 3, 4))
    p = parameters(m)
    z = x[..., None]
    for layer in p["convolutions"].values():
        z = np.tanh(periodic_convolution(z, layer["kernel"], layer["bias"]))
    out = affine(np.tanh(affine(z.mean((-3, -2)), p["readout"])), p["head"])
    np.testing.assert_allclose(
        m(x.reshape(5, -1)), out[:, 0] + 1j * out[:, 1], atol=5e-6
    )
