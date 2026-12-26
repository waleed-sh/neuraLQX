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


"""Check proposal probabilities, Hastings corrections and physical sector preservation."""

from collections import Counter
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import SU2GaugeInvariantHilbert
from neuralqx.hilbert import random_state
from neuralqx.hilbert.su2.proposals import propose_metropolis
from neuralqx.hilbert.su2.proposals.metropolis import exchange_geometry
from neuralqx.hilbert.su2.proposals.metropolis import parity_sector
from neuralqx.hilbert.su2.proposals.metropolis import random_sector_warmup

from .reference import assert_frequencies
from .reference import dipole_basis
from .reference import singlets


@pytest.mark.jaxjit
def test_global_proposal_and_hastings_ratio_against_exact_transition_matrix(dipole):
    s = SU2GaugeInvariantHilbert(dipole, 1)
    basis = dipole_basis(1)
    counts_by_edges = Counter(tuple(row[:4]) for row in basis)
    # Eight even edge-parity patterns. The four-spin pattern admits two
    # channels at each vertex, hence four different states share its probability.
    q = np.array([1 / (8 * counts_by_edges[tuple(row[:4])]) for row in basis])
    id_by_state = {tuple(row): i for i, row in enumerate(basis)}
    samples_per_row = 2048
    starts = jnp.repeat(basis, samples_per_row, axis=0)
    step = jax.jit(
        lambda k, x: propose_metropolis(
            s, k, x, weights=(0.0, 0.0, 0.0, 1.0), stay_probability=0.0
        )
    )
    candidates, log_ratio = step(jax.random.key(881), starts)
    ids = np.array([id_by_state[tuple(row)] for row in np.asarray(candidates)]).reshape(
        len(q), -1
    )
    expected_ratio = np.log(q[:, None] / q[ids])
    np.testing.assert_allclose(
        np.asarray(log_ratio).reshape(ids.shape), expected_ratio, atol=3e-6
    )
    # Apply the returned correction to a nonuniform physical target. Each row
    # starts from independent replicas, so categorical sampling bounds apply.
    target = np.where(basis[:, 0] == 1, 2.0, 1.0)
    accept = np.minimum(
        1, target[None, :] * q[:, None] / (target[:, None] * q[None, :])
    )
    kernel = q[None, :] * accept
    kernel[np.diag_indices_from(kernel)] += 1 - kernel.sum(1)
    np.testing.assert_allclose(target[:, None] * kernel, (target[:, None] * kernel).T)
    ratios = (target[ids] / target[:, None]) * np.exp(
        np.asarray(log_ratio).reshape(ids.shape)
    )
    draws = np.random.default_rng(116).random(ids.shape)
    updated = np.where(draws < ratios, ids, np.arange(len(q))[:, None])
    for row, accepted, expected in zip(ids, updated, kernel, strict=True):
        assert_frequencies(np.bincount(row, minlength=len(q)), q)
        assert_frequencies(np.bincount(accepted, minlength=len(q)), expected)


@pytest.mark.parametrize("pairs", [None, ((0, 1),)])
def test_edge_exchange_conserves_spin_content_and_respects_allowed_pairs(dipole, pairs):
    s = SU2GaugeInvariantHilbert(dipole, 1)
    initial = jnp.tile(s.require_completed_state([1, 0, 1, 0]), (256, 1))
    result, correction = propose_metropolis(
        s,
        jax.random.key(11),
        initial,
        weights=(0.0, 0.0, 0.0, 0.0, 1.0),
        stay_probability=0.0,
        exchange_pairs=pairs,
    )
    edges = np.asarray(result[:, :4])
    np.testing.assert_array_equal(edges.sum(1), 2)
    if pairs:
        np.testing.assert_array_equal(edges, np.broadcast_to([0, 1, 1, 0], edges.shape))
    else:
        assert len(np.unique(edges, axis=0)) == 5
    np.testing.assert_array_equal(correction, 0)
    assert np.asarray(s.is_valid(result)).all()


def test_parity_sector_initialization_and_moves(dipole):
    s = SU2GaugeInvariantHilbert(dipole, 2)
    parity = (1, 1, 0, 0)
    key = jax.random.key(14)
    draws = random_sector_warmup(s, key, 256, 8, parity)
    np.testing.assert_array_equal(
        np.asarray(draws[:, :4]) % 2, np.broadcast_to(parity, (256, 4))
    )
    assert np.asarray(s.is_valid(draws)).all()
    assert len(np.unique(draws, axis=0)) > 1
    initial = random_sector_warmup(s, key, 2, 0, parity)
    np.testing.assert_array_equal(initial[:, :4], [parity, parity])
    assert random_sector_warmup(s, key, 0, 2, parity).shape == (0, s.size)
    assert parity_sector(s, 1) == (1,) * 4
    for invalid in [(0,), (0, 1, 0, 0), (0, 0, 2, 0)]:
        with pytest.raises(ValueError):
            parity_sector(s, invalid)
    with pytest.raises(ValueError):
        parity_sector(SU2GaugeInvariantHilbert(dipole, 0), 1)
    with pytest.raises(TypeError):
        parity_sector(None, None)
    for invalid in [((0, 0),), ((-1, 0),), ((0, 4),), (), ((1,),)]:
        with pytest.raises(ValueError):
            exchange_geometry(s, invalid)


def test_global_moves_obey_the_spin_triangle_and_the_open_boundary():
    a, b = (0, 0, 0), (1, 0, 0)
    graphs = [
        Graph([(a, b)] * 3, is_planar=True),
        Graph([(a, b), (a, (0, 1, 0)), (a, (0, 0, 1))]),
    ]
    for graph in graphs:
        s = SU2GaugeInvariantHilbert(graph, 2)
        vacuum = jnp.zeros((4096, 3), dtype=jnp.int32)
        proposed, _ = propose_metropolis(
            s,
            jax.random.key(73),
            vacuum,
            weights=(0.0, 0.0, 0.0, 1.0),
            stay_probability=0.0,
        )
        if graph.n_vertices == 2:
            support = {
                spins for spins in product(range(3), repeat=3) if singlets(spins)
            }
        else:
            # Each degree-one boundary forces its incident edge into the trivial irrep.
            support = {(0, 0, 0)}
        assert set(map(tuple, np.unique(proposed, axis=0))) == support


@pytest.mark.jaxjit
def test_coherent_loop_reaches_both_edge_parity_sectors_on_a_long_cycle():
    n = 8
    graph = Graph([((i, 0, 0), ((i + 1) % n, 0, 0)) for i in range(n)], is_planar=True)
    s = SU2GaugeInvariantHilbert(graph, 1)
    x = jnp.zeros((4096, n), dtype=jnp.int32)
    y, log_ratio = jax.jit(
        lambda key: propose_metropolis(
            s,
            key,
            x,
            weights=(1.0, 0.0, 0.0, 0.0),
            stay_probability=0.0,
            coherent_loop_probability=1.0,
        )
    )(jax.random.key(1))
    np.testing.assert_array_equal(y, np.broadcast_to(y[:, :1], y.shape))
    np.testing.assert_array_equal(log_ratio, 0)
    # One common sign raises every edge, the opposite sign is rejected at the vacuum boundary.
    assert_frequencies(np.bincount(np.asarray(y[:, 0]), minlength=2), [0.5, 0.5])
    draws = s.random_state(jax.random.key(8), 128)
    np.testing.assert_array_equal(draws, np.broadcast_to(draws[:, :1], draws.shape))
    assert set(np.asarray(draws[:, 0])) == {0, 1}


def test_exact_initialization_is_uniform_over_states_including_channel_multiplicity(
    dipole,
):
    s = SU2GaugeInvariantHilbert(dipole, 1, exact=True, random_init="vacuum")
    basis = dipole_basis(1)
    key = jax.random.key(43)
    draws = np.asarray(random_state(s, key, (64, 128), dtype=jnp.float32))
    assert draws.shape == (64, 128, 6) and draws.dtype == np.float32
    counts = [np.count_nonzero(np.all(draws == row, axis=-1)) for row in basis]
    assert sum(counts) == 8192
    assert_frequencies(counts, np.full(len(basis), 1 / len(basis)))
    np.testing.assert_array_equal(s.random_state(key, 3, method="vacuum"), 0)
    implicit = SU2GaugeInvariantHilbert(dipole, 1, init_warmup=2)
    np.testing.assert_array_equal(
        implicit.random_state(key, method="metropolis", n_steps=0), np.zeros(6)
    )
    result = implicit.random_state(key)
    assert result.shape == (6,) and bool(implicit.is_valid(result))
    assert implicit.random_state(key, (0, 2), n_steps=2).shape == (0, 2, 6)
    zero = SU2GaugeInvariantHilbert(dipole, 0)
    np.testing.assert_array_equal(zero.random_state(key, 2), np.zeros((2, 6)))
    state, weight = propose_metropolis(zero, key, jnp.zeros((1, 6), dtype=jnp.int32))
    np.testing.assert_array_equal(state, 0)
    np.testing.assert_array_equal(weight, 0)
    for options in [dict(n_steps=-1), dict(n_steps=True), dict(method="invalid")]:
        with pytest.raises(ValueError):
            s.random_state(key, **options)
