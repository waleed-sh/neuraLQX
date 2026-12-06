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


from collections import Counter
from itertools import product
from math import comb

import networkx as nx
import numpy as np
import pytest

from neuralqx import graph as families

from .reference import observed_circuits

pytestmark = pytest.mark.installed_wheel


def topology(graph):
    model = nx.Graph()
    model.add_nodes_from(graph.vertices)
    model.add_edges_from(edge.vertices for edge in graph.edges)
    return model


@pytest.mark.parametrize(
    ("factory", "args", "reference", "girth", "shortest"),
    [
        (families.Grid2D, (3, 4), nx.grid_2d_graph(3, 4), 4, 6),
        (families.Grid2D, (3, 4, True), nx.grid_2d_graph(3, 4, periodic=True), 3, 4),
        (families.Grid2D, (2, 4, True), nx.circular_ladder_graph(4), 4, 6),
        (families.LadderGraph, (4,), nx.ladder_graph(4), 4, 3),
        (families.CircularLadderGraph, (5,), nx.circular_ladder_graph(5), 4, 5),
        (families.DodecahedralGraph, (), nx.dodecahedral_graph(), 5, 12),
        (families.K5Graph, (), nx.complete_graph(5), 3, 10),
        (families.HypercubeGraph, (3,), nx.hypercube_graph(3), 4, 6),
        (families.SingleVertexGraph, (4,), nx.star_graph(4), 0, 0),
        (
            families.HexagonalLatticeGraph,
            (2, 2),
            nx.hexagonal_lattice_graph(2, 2),
            6,
            4,
        ),
    ],
    ids=[
        "grid",
        "periodic-grid",
        "two-row-periodic",
        "ladder",
        "prism",
        "dodecahedron",
        "complete-five",
        "cube",
        "star",
        "honeycomb",
    ],
)
@pytest.mark.parametrize("non_planar", [False, True])
def test_family_topology_survives_embedding_choice(
    factory, args, reference, girth, shortest, non_planar
):
    graph = factory(*args, non_planar=non_planar)
    assert graph.is_planar is (not non_planar)
    assert graph.n_edges == reference.number_of_edges()
    assert graph.n_vertices == reference.number_of_nodes()
    assert nx.is_isomorphic(topology(graph), reference)
    assert [len(loop) for loop in graph.minimal_loops()] == [girth] * shortest
    assert type(graph).__name__ in repr(graph)


@pytest.mark.parametrize("dimension", [1, 2, 3, 4])
def test_hypercube_adjacency_spectrum(dimension):
    graph = families.HypercubeGraph(dimension)
    assert graph.N == dimension
    assert graph.is_planar == (dimension <= 2)
    # The adjacency is a sum of independent single-bit flips.
    expected = [
        dimension - 2 * k
        for k in range(dimension + 1)
        for _ in range(comb(dimension, k))
    ]
    actual = np.linalg.eigvalsh(nx.to_numpy_array(topology(graph)))
    np.testing.assert_allclose(actual, sorted(expected), atol=1e-12, rtol=0)


@pytest.mark.parametrize("periodic", [False, True])
def test_triangular_patch_and_torus(periodic):
    rows, cols = 4, 5
    graph = families.TriangularLatticeGraph(rows, cols, periodic=periodic)
    model = topology(graph)
    faces = 2 * rows * cols if periodic else 2 * (rows - 1) * (cols - 1)
    # Euler characteristic is zero for a torus, one for an open disk.
    assert graph.n_vertices - graph.n_edges + faces == (0 if periodic else 1)
    assert graph.n_vertices == rows * cols
    assert graph.n_minimal_loops == faces
    assert all(len(loop) == 3 for loop in graph.minimal_loops())
    assert nx.is_connected(model)
    if periodic:
        assert set(dict(model.degree()).values()) == {6}
    assert (graph.m, graph.n, graph.periodic) == (rows, cols, periodic)
    assert "TriangularLatticeGraph" in repr(graph)


def test_open_grid_edges_are_nearest_neighbours_without_wraparound():
    grid = families.Grid2D(2, 3)
    expected = {
        frozenset((a, b))
        for a in product(range(2), range(3))
        for b in product(range(2), range(3))
        if sum(abs(i - j) for i, j in zip(a, b, strict=True)) == 1
    }
    assert {
        frozenset((edge.start[:2], edge.end[:2])) for edge in grid.edges
    } == expected
    assert (grid.m, grid.n, grid.periodic) == (2, 3, False)
    assert families.LadderGraph(3).ladder_length == 3
    assert families.CircularLadderGraph(3).ladder_length == 3
    hexagon = families.HexagonalLatticeGraph(1, 1)
    assert (hexagon.m, hexagon.n, hexagon.periodic) == (1, 1, False)
    assert hexagon.n_edges == hexagon.n_vertices == 6


def test_star_orientation_selects_incoming_and_outgoing_spokes():
    directions = (-1, 1, -1, 1)
    graph = families.SingleVertexGraph(4, orientation=directions)
    centre = next(v for v in graph.vertices if graph.valence(v) == 4)
    assert (graph.vertex_valence, graph.orientation) == (4, directions)
    assert [1 if e.start == centre else -1 for e in graph.edges] == list(directions)
    assert Counter(graph.valence(v) for v in graph.vertices) == {1: 4, 4: 1}


@pytest.mark.parametrize("closed", [False, True])
@pytest.mark.parametrize(
    "options",
    [{}, {"non_planar": True}, {"non_planar": True, "random_embedding": True}],
)
def test_half_ladder_radial_chain_and_transverse_index_partition(closed, options):
    graph = families.HalfLadderGraph(3, connected=closed, **options)
    assert graph.is_connected is closed
    assert set(graph.vertices_k).isdisjoint(graph.vertices_mu)
    assert set(graph.vertices_k) | set(graph.vertices_mu) == set(graph.vertices)
    assert len(graph.edges_k) == 3 + closed
    assert list(graph.edges_k + graph.edges_mu) == graph.edges
    assert graph.edges_mu_idx == tuple(range(3 + closed, 7 + closed))
    assert "HalfLadderGraph" in repr(graph)
    for i, (k, mu) in enumerate(zip(graph.vertices_k, graph.vertices_mu, strict=True)):
        outgoing = graph.edges_mu[i]
        assert outgoing.vertices == (k, mu)
        transverse, radial = graph.get_edges_at_k_vertex(k)
        assert transverse == [outgoing]
        assert set(radial) == set(graph.edges_at(k)) - {outgoing}
        assert graph.get_edges_at_k_vertex(k, dual_rep=True) == (
            [graph.edges_mu_idx[i]],
            [graph.edge_to_index(e) for e in radial],
        )
        assert graph.has_k_vertex_neighbours(k, "left") == (closed or i > 0)
        assert graph.has_k_vertex_neighbours(k, "right") == (closed or i < 3)
        if not closed or 0 < i < 3:
            minus = [i - 1] if i > 0 else []
            plus = [i] if i < 3 else []
            assert graph.get_kminus_kplus(k, dual_rep=True) == [minus, plus]
    with pytest.raises(ValueError, match="k-vertex"):
        graph.get_edges_at_k_vertex(graph.vertices_mu[0])
    with pytest.raises(ValueError, match="k-vertex"):
        graph.has_k_vertex_neighbours(graph.vertices_mu[0], "left")
    with pytest.raises(ValueError, match="direction"):
        graph.has_k_vertex_neighbours(graph.vertices_k[0], "up")


@pytest.mark.parametrize(
    "options",
    [{}, {"non_planar": True}, {"non_planar": True, "random_embedding": True}],
)
def test_closed_two_vertex_ladder_preserves_both_physical_radial_links(options):
    graph = families.HalfLadderGraph(1, connected=True, **options)
    charges = np.array([1, -1, 0, 0])
    for index, edge in enumerate(graph.edges_k):
        for traversal in (edge, (edge.end, edge.start, edge.key)):
            assert charges[graph.edge_to_index(traversal)] == (1, -1)[index]
    assert len({edge.key for edge in graph.edges_k}) == 2
    (circuit,) = graph.all_loops()
    assert sorted(graph.edge_to_index(e) for e in circuit.edges) == [0, 1]
    assert observed_circuits(graph.minimal_loops()) == observed_circuits([circuit])


@pytest.mark.parametrize("segments", [1, 2, 3, 7])
def test_closed_radial_chain_has_one_incoming_and_one_outgoing_link_at_the_seam(
    segments,
):
    graph = families.HalfLadderGraph(segments, connected=True)
    for i, vertex in enumerate(graph.vertices_k):
        previous = (i - 1) % (segments + 1)
        assert graph.get_kminus_kplus(vertex, dual_rep=True) == [[previous], [i]]
        assert graph.get_kminus_kplus(vertex) == [
            [graph.edges_k[previous]],
            [graph.edges_k[i]],
        ]


@pytest.mark.parametrize(
    ("factory", "args", "kwargs", "error"),
    [
        (families.Grid2D, (True, 3), {}, TypeError),
        (families.Grid2D, (1, 0), {}, ValueError),
        (families.HypercubeGraph, (0,), {}, ValueError),
        (families.LadderGraph, (1,), {}, ValueError),
        (families.CircularLadderGraph, (2,), {}, ValueError),
        (families.TriangularLatticeGraph, (2, 1), {}, ValueError),
        (
            families.HexagonalLatticeGraph,
            (1, 2),
            {"periodic": True},
            NotImplementedError,
        ),
        (families.SingleVertexGraph, (3,), {"orientation": [1]}, ValueError),
        (families.SingleVertexGraph, (2,), {"orientation": [1, 0]}, ValueError),
    ],
)
def test_invalid_family_parameters(factory, args, kwargs, error):
    with pytest.raises(error):
        factory(*args, **kwargs)
