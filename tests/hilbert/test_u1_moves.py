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


"""Support and balance of free-edge and closed-loop moves in a finite gauge group."""

from collections import Counter

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import AdjacentSiteUpdate
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.hilbert import propose
from neuralqx.hilbert.u1 import AbstractU1Move
from neuralqx.hilbert.u1 import FreeEdgeFlipAllGauge
from neuralqx.hilbert.u1 import FreeEdgeFlipSingleGauge
from neuralqx.hilbert.u1 import PlaquetteFlipAllGauge
from neuralqx.hilbert.u1 import PlaquetteFlipSingleGauge
from neuralqx.hilbert.u1 import modular_add
from neuralqx.hilbert.u1 import signed_modular_sum
from neuralqx.hilbert.u1 import wrap_values

from .reference import assert_frequencies


@pytest.mark.jaxjit
def test_cyclic_charge_arithmetic_uses_the_physical_grid():
    charges = np.arange(-3, 4) * 0.5
    lhs, rhs = np.meshgrid(charges, charges, indexing="ij")
    # Integer ticks are an independent model of the cyclic group of order seven.
    expected = (((2 * lhs + 2 * rhs).astype(int) + 3) % 7 - 3) / 2
    kwargs = dict(q_min=-1.5, step=0.5, local_size=7)
    np.testing.assert_array_equal(
        jax.jit(lambda x, y: modular_add(x, y, **kwargs))(lhs, rhs), expected
    )
    np.testing.assert_array_equal(wrap_values(lhs + 14, **kwargs), lhs)
    terms = np.stack((lhs, -rhs), axis=-1)
    np.testing.assert_array_equal(
        signed_modular_sum(terms, [1, -1], **kwargs), expected
    )


@pytest.mark.jaxjit
@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize(
    "all_gauge,adjacent", [(False, False), (False, True), (True, False), (True, True)]
)
def test_free_moves_have_the_requested_support(
    triangle, constrained, all_gauge, adjacent
):
    if constrained:
        space = U1GaugeInvariantHilbert(
            triangle, cutoff=2, gauge_dimensions=2, auto_constraint=True
        )
        free = space.topology.free
    else:
        space = U1Hilbert(triangle, cutoff=2, gauge_dimensions=2)
        free = (0, 1, 2)
    x = jnp.full((2, 192, 6), 2)
    key = jax.random.key(21)
    move = (FreeEdgeFlipAllGauge if all_gauge else FreeEdgeFlipSingleGauge)(
        1, adjacency=adjacent
    )
    sample = jax.jit(lambda k, row: propose(space, move, k, row))(key, x)
    np.testing.assert_array_equal(
        space.flip_state(
            x, key, adjacency=adjacent, scope="all" if all_gauge else "single"
        ),
        sample,
    )
    blocks = np.asarray(sample).reshape(-1, 2, 3)
    assert np.isin(blocks, range(-2, 3)).all()
    selected = blocks[:, :, free]
    changed = selected != 2
    if adjacent:
        assert np.isin(selected, [-2, 1, 2]).all()
        counts = changed.sum(-1) if all_gauge else changed.sum((1, 2))
        np.testing.assert_array_equal(counts, 1)
        destinations = changed.sum(0)
        if all_gauge:
            for gauge in destinations:
                assert_frequencies(gauge, np.full(len(free), 1 / len(free)))
        else:
            assert_frequencies(
                destinations.ravel(), np.full(destinations.size, 1 / destinations.size)
            )
        new_values = selected[changed]
        assert_frequencies(
            [np.count_nonzero(new_values == x) for x in (-2, 1)], [0.5, 0.5]
        )
    else:
        assert (changed.sum(-1) <= 1).all()
        if not all_gauge:
            assert (changed.sum((1, 2)) <= 1).all()
    if constrained:
        np.testing.assert_array_equal(
            blocks, np.broadcast_to(blocks[..., :1], blocks.shape)
        )
    np.testing.assert_array_equal(
        space.flip_state(x[0, 0], key, number_of_edges=0), x[0, 0]
    )


@pytest.mark.parametrize("all_gauge", [False, True])
def test_plaquettes_sample_oriented_circulations_on_a_directed_triangle(
    triangle, all_gauge
):
    space = U1GaugeInvariantHilbert(
        triangle, cutoff=1, gauge_dimensions=2, auto_constraint=True
    )
    rows = jnp.zeros((4096, 6), dtype=jnp.int32)
    key = jax.random.key(112)
    move = PlaquetteFlipAllGauge() if all_gauge else PlaquetteFlipSingleGauge()
    sample = np.asarray(propose(space, move, key, rows))
    np.testing.assert_array_equal(
        space.plaquette_flip(rows, key, all_gauge=all_gauge), sample
    )
    q = sample.reshape(-1, 2, 3)
    np.testing.assert_array_equal(q, np.broadcast_to(q[..., :1], q.shape))
    charges = q[:, :, 0]
    support = (
        ((-1, -1), (-1, 1), (1, -1), (1, 1))
        if all_gauge
        else ((0, 1), (0, -1), (1, 0), (-1, 0))
    )
    counts = [np.count_nonzero(np.all(charges == pair, axis=1)) for pair in support]
    assert sum(counts) == len(rows)
    assert_frequencies(counts, [0.25] * 4)


@pytest.mark.jaxjit
@pytest.mark.parametrize("constrained", [False, True])
def test_reversing_one_link_reverses_its_flux_increment(constrained):
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    graph = Graph([(a, b), (c, b), (c, a)], is_planar=True)
    if constrained:
        space = U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
        initial = [2, -2, 2]
    else:
        space = U1Hilbert(graph, cutoff=2)
        initial = [2, 2, -1]
    batch = np.tile(initial, (512, 1)).astype(np.int32)
    move = jax.jit(lambda h, k, x: h.plaquette_flip(x, k, all_gauge=False))
    proposals = move(space, jax.random.key(144), batch)
    change = (np.asarray(proposals) - batch + 2) % 5 - 2
    counts = Counter(map(tuple, change))
    assert set(counts) == {(1, -1, 1), (-1, 1, -1)}
    assert_frequencies(list(counts.values()), [0.5, 0.5])


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("signs", [(1, 1, 1, 1), (1, -1, 1, -1)])
def test_parallel_link_plaquette_moves_flux_between_exactly_two_links(
    constrained, signs
):
    a, b = (0, 0, 0), (1, 0, 0)
    graph = Graph([(a, b) if s == 1 else (b, a) for s in signs], is_planar=True)
    space = (
        U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
        if constrained
        else U1Hilbert(graph, cutoff=2)
    )
    proposals = space.plaquette_flip(
        jnp.zeros((1536, 4), dtype=jnp.int32), jax.random.key(29)
    )
    # In a common orientation any two-link circulation transfers one unit
    # from one physical link to another. Other links keep their original flux.
    arrows = np.eye(4, dtype=int)
    allowed = {
        tuple(left - right)
        for i, left in enumerate(arrows)
        for j, right in enumerate(arrows)
        if i != j
    }
    counts = Counter(map(tuple, np.asarray(proposals) * signs))
    assert set(counts) == allowed
    assert_frequencies([counts[x] for x in sorted(allowed)], np.full(12, 1 / 12))


def test_move_validation_and_unavailable_loops(triangle):
    s = U1Hilbert(Graph([((0, 0, 0), (1, 0, 0))]), cutoff=1)
    key = jax.random.key(5)
    with pytest.raises(NotImplementedError):
        s.plaquette_flip([0], key)
    with pytest.raises(ValueError):
        s.flip_state([0], key, 2)
    for cls in (FreeEdgeFlipSingleGauge, FreeEdgeFlipAllGauge):
        with pytest.raises(ValueError):
            cls(-1)
    for move in (object(), AbstractU1Move()):
        with pytest.raises(TypeError):
            s.propose(move, key, [0])
    generic = s.propose(AdjacentSiteUpdate(), key, [1])
    assert int(generic[0]) in (-1, 0)
