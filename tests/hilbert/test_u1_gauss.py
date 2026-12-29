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


"""Exhaust the finite charge sectors and compare against Kirchhoff's law at each vertex."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.hilbert import random_state
from neuralqx.hilbert.u1 import GaugeRelation
from neuralqx.hilbert.u1 import U1CyclicGaugeFixingError
from neuralqx.hilbert.u1 import U1GaugeFixingError
from neuralqx.hilbert.u1 import auto_gauge_fixing
from neuralqx.hilbert.u1 import build_topology
from neuralqx.hilbert.u1 import edge_to_index
from neuralqx.hilbert.u1 import parse_gauge_fixing
from neuralqx.hilbert.u1 import pretty_gauge_fixing
from neuralqx.hilbert.u1.utils import scientific_int

from .reference import assert_frequencies
from .reference import product_states

A, B, C = (0, 0, 0), (1, 0, 0), (0, 1, 0)


def divergence(graph, states, components):
    charges = np.asarray(states).reshape(-1, components, graph.n_edges)
    incidence = np.array(
        [
            [
                int(edge.start == vertex) - int(edge.end == vertex)
                for edge in graph.edges
            ]
            for vertex in graph.vertices
        ]
    )
    return charges @ incidence.T


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
@pytest.mark.parametrize(
    "edges,components",
    [
        ([(A, A)], 1),
        ([(A, B), (B, C)], 2),
        ([(A, A), (A, B)], 1),
        ([(A, B), (B, B)], 2),
        ([(A, B), (B, A), (A, B)], 2),
        ([(A, B), (C, B), (C, A)], 2),
    ],
    ids=[
        "self-loop",
        "tree",
        "loop-at-root",
        "loop-at-leaf",
        "parallel-links",
        "oriented-triangle",
    ],
)
def test_constructed_basis_is_exact_kernel_of_modular_divergence(edges, components):
    graph = Graph(edges, is_planar=True)
    space = U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=components, auto_constraint=True
    )
    rows = product_states(*[(-1, 0, 1)] * space.size)
    valid = np.all(divergence(graph, rows, components) % 3 == 0, axis=(1, 2))
    basis = rows[valid]
    cycle_rank = graph.n_edges - graph.n_vertices + 1
    assert len(basis) == 3 ** (cycle_rank * components) == space.dimension
    assert space.constraint.dimension(space) == space.dimension
    assert space.gauge_fixing_topology.n_free == cycle_rank
    assert space.constraints_base == space.relations
    assert space.is_indexable
    # Lexicographic order is on independent charges, not the complete row.
    sites = [
        component * graph.n_edges + edge
        for component in range(components)
        for edge in space.topology.free
    ]
    ordered = np.asarray(sorted(basis, key=lambda x: tuple(x[sites])))
    np.testing.assert_array_equal(space.all_states(), ordered)
    np.testing.assert_array_equal(
        space.states_to_numbers(ordered), np.arange(len(basis))
    )
    np.testing.assert_array_equal(jax.jit(space.is_valid)(rows), valid)
    np.testing.assert_array_equal(jax.vmap(space.is_gauge_invariant)(rows), valid)
    projected = np.asarray(jax.jit(space.reimpose_gauge_fixing)(rows))
    np.testing.assert_array_equal(np.unique(projected, axis=0), basis)
    np.testing.assert_array_equal(projected[valid], basis)
    np.testing.assert_array_equal(space.reimpose_gauge_fixing(projected), projected)
    sample = np.asarray(random_state(space, jax.random.key(42), (16, 64)))
    np.testing.assert_array_equal(divergence(graph, sample, components) % 3, 0)
    assert sample.shape == (16, 64, space.size)
    assert np.isin(sample, (-1, 0, 1)).all()
    if 1 < len(basis) <= 9:
        counts = [np.count_nonzero(np.all(sample == row, axis=-1)) for row in basis]
        assert_frequencies(counts, np.full(len(basis), 1 / len(basis)))


def test_dependency_order_and_signed_edge_notation_are_physically_equivalent(triangle):
    # q0 = q1 - q2 and q1 = -q2 describe an acyclic chain even in this order.
    edge = triangle.index_to_edge(2)
    spec = [[[0], ["+1", "N", edge]], [["1"], ["-2"]]]
    space = U1GaugeInvariantHilbert(triangle, cutoff=2, gauge_fixing=spec)
    states = product_states(*[range(-2, 3)] * 3)
    free = states[:, 2]
    q1 = (-free + 2) % 5 - 2
    q0 = (q1 - free + 2) % 5 - 2
    projected = np.stack((q0, q1, free), axis=1)
    np.testing.assert_array_equal(space.reimpose_gauge_fixing(states), projected)
    np.testing.assert_array_equal(
        space.check_states(states), (states == projected).all(-1)
    )
    np.testing.assert_array_equal(space.reimpose_gauge_fixing(states[0]), projected[0])
    assert space.dimension == 5 and space.topology.free == (2,)
    assert "n_free=1" in repr(space) and "=" in space.gauge_fixing_pretty()
    assert parse_gauge_fixing(triangle, [[[0], ["N", "-1"]]]) == (
        GaugeRelation(0, ((1, 1),)),
    )
    token = (tuple(A), tuple(B), 0)
    assert edge_to_index(triangle, str(token)) == edge_to_index(triangle, "+0") == 0
    assert "-" in pretty_gauge_fixing(triangle, space.relations)
    assert pretty_gauge_fixing(triangle, (GaugeRelation(0, ()),)).endswith("= 0")
    assert pretty_gauge_fixing(triangle, ()) == "No gauge-fixing relations."


@pytest.mark.parametrize(
    "spec",
    [
        None,
        [[[0]]],
        [[[], [1]]],
        [[[0, 1], [2]]],
        [[[0], [1]], [[0], [2]]],
        [[[3], []]],
        [[[0], ["missing"]]],
    ],
)
def test_malformed_gauge_equations_are_rejected(triangle, spec):
    with pytest.raises(U1GaugeFixingError):
        parse_gauge_fixing(triangle, spec)


def test_invalid_topologies_never_produce_a_projector(triangle):
    with pytest.raises(U1CyclicGaugeFixingError):
        U1GaugeInvariantHilbert(
            triangle, cutoff=1, gauge_fixing=[[[0], [1]], [[1], [0]]]
        )
    for relation in (GaugeRelation(3, ()), GaugeRelation(0, ((-1, 1),))):
        with pytest.raises(U1GaugeFixingError):
            build_topology([relation], n_edges=3)
    with pytest.raises(ValueError):
        GaugeRelation(0, ((1, 0),))
    with pytest.raises(ValueError):
        U1GaugeInvariantHilbert(
            triangle, cutoff=1, gauge_fixing=[], auto_constraint=True
        )
    with pytest.raises(TypeError):
        U1GaugeInvariantHilbert(triangle, cutoff=0.5, auto_constraint=True)
    with pytest.raises(U1GaugeFixingError, match="disconnected"):
        auto_gauge_fixing(Graph([(A, B), (C, (0, 2, 0))], is_planar=True))


@pytest.mark.parametrize(
    "options,domain",
    [
        (dict(cutoff=1), (-1, 0, 1)),
        (dict(cutoff=0.5, step=0.5), (-0.5, 0, 0.5)),
        (dict(cutoff=1, positive_qn=True), (0, 1, 2)),
        (dict(cutoff=1, positive_qn=True, qn_start=3), (3, 4, 5)),
    ],
)
def test_quantum_number_domains_and_component_order(triangle, options, domain):
    s = U1Hilbert(triangle, gauge_dimensions=2, **options)
    assert (s.q_min, s.q_max, s.q_step) == (
        domain[0],
        domain[-1],
        domain[1] - domain[0],
    )
    assert s.local_size == 3 and s.is_indexable and len(s.local_spaces) == 6
    assert s.local_sizes == (3,) * 6 and s.dtype == s.local_space.dtype
    assert s.dimensions_pretty == str(s.dimension) and "n_edges=3" in repr(s)
    rows = product_states(*[domain] * 6)
    np.testing.assert_array_equal(s.all_states(), rows)
    np.testing.assert_array_equal(s.is_valid(rows), True)
    np.testing.assert_array_equal(s.gauge_view(rows), rows.reshape(-1, 2, 3))
    np.testing.assert_array_equal(s.flatten_gauge_view(rows.reshape(-1, 2, 3)), rows)
    view = s.view(rows)
    np.testing.assert_array_equal(view.edges, rows.reshape(-1, 2, 3).swapaxes(-2, -1))
    np.testing.assert_array_equal(s.flatten(view), rows)
    np.testing.assert_array_equal(s.edge_values(rows, 1), rows[:, [1, 4]])
    samples = np.asarray(random_state(s, jax.random.key(2), (5, 4), dtype=jnp.float32))
    assert samples.shape == (5, 4, 6) and samples.dtype == np.float32
    assert np.isin(samples, domain).all()
    for fn in (
        s.states_to_local_indices,
        s.gauge_view,
        s.local_indices_to_states,
        s.local_states_valid,
        s.flatten_gauge_view,
    ):
        with pytest.raises(ValueError):
            fn(jnp.ones((2, 5)))


def test_incompatible_charge_grids(triangle):
    for options, error in [
        (dict(step=0), ValueError),
        (dict(step=3), ValueError),
        (dict(gauge_dimensions=True), TypeError),
        (dict(gauge_dimensions=0), ValueError),
    ]:
        with pytest.raises(error):
            U1Hilbert(triangle, cutoff=1, **options)
    assert scientific_int(10**64) == "1.0000e+64"
