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


from itertools import combinations

import numpy as np
import pytest

from neuralqx.graph import AbstractGraph
from neuralqx.graph import Graph
from neuralqx.graph import utils
from neuralqx.utils.typing import Edge
from neuralqx.utils.typing import Vertex

A, B, C, D = (2, 0, 0), (0, 1, 0), (0, 0, 3), (-1, 1, 0)


def test_keys_orientation_and_incidence_are_independent():
    declared = [(B, A), (A, C), (A, B), (D, A), (B, A)]
    graph = Graph(declared)
    expected_edges = [
        Edge(a, b, k) for (a, b), k in zip(declared, (0, 0, 1, 0, 2), strict=True)
    ]
    assert graph.edges == expected_edges
    assert graph.vertices == list(map(Vertex.from_like, (B, A, C, D)))
    assert (graph.n_edges, graph.n_vertices) == (5, 4)
    for i, edge in enumerate(expected_edges):
        reverse = (edge.end, edge.start, edge.key)
        assert graph.mapping[edge] == graph.edge_to_index(reverse) == i
        assert graph.inverse_mapping[i] == graph.index_to_edge(i) == edge
        assert graph.map_edge_to_dual_vertex(edge) == i
        assert graph.dual_vertex_to_edge(i) == edge
    for v in graph.vertices:
        incoming = [edge for edge in expected_edges if edge.end == v]
        outgoing = [edge for edge in expected_edges if edge.start == v]
        incident = [edge for edge in expected_edges if v in edge.vertices]
        assert graph.edges_at(v) == incident
        assert graph.valence(v) == len(incident)
        assert graph.edges_from(v) == outgoing
        assert graph.edges_to(v) == incoming
        assert graph.connectivity[v] == {"incoming": incoming, "outgoing": outgoing}


def test_keyed_and_unkeyed_inputs_own_their_graph_value():
    declarations = [(A, B, 8), Edge(C, B, 2)]
    graph = Graph(declarations)
    equal = Graph([Edge(A, B, 8), (C, B, 2)])
    declarations.clear()
    assert graph == graph
    assert graph == equal
    assert {graph: "stored"}[equal] == "stored"
    assert graph != Graph(graph.edges, is_planar=True)
    assert graph != Graph(list(reversed(graph.edges)))
    assert graph != object()
    assert "n_edges=2" in repr(graph)
    with pytest.raises(TypeError):
        AbstractGraph([])


@pytest.mark.parametrize(
    ("bad", "error"),
    [
        ([(A, B), (A, C, 4)], TypeError),
        ([(A, B), "ab"], TypeError),
        ([(A, B, 4, 5)], TypeError),
        ([((1, 2), B)], TypeError),
        ([((0, True, 0), A)], TypeError),
        ([(A, B, 1.2)], TypeError),
        ([(A, B, -1)], ValueError),
    ],
)
def test_invalid_declarations_fail_at_construction(bad, error):
    with pytest.raises(error):
        Graph(bad)


def test_unknown_edge_or_index_never_aliases_an_existing_link():
    graph = Graph([(A, B, 2)])
    for unknown in ((A, B, 0), (B, C, 2)):
        with pytest.raises(KeyError):
            graph.edge_to_index(unknown)
    for outside in (-1, 1):
        with pytest.raises(IndexError):
            graph.index_to_edge(outside)
    with pytest.raises(TypeError, match="index 1"):
        utils.validate_vertices([(A, B), (C, "invalid")])
    with pytest.raises(AttributeError):
        _ = utils.absent_graph_operation


def test_empty_graph_and_isolated_dual_vertex():
    graph = Graph([])
    assert (
        graph.n_vertices,
        graph.n_edges,
        graph.n_dual_vertices,
        graph.n_dual_edges,
    ) == (0,) * 4
    assert graph.signs == graph.dual_signs == graph.dual_adjacency == {}
    assert graph.all_loops() == graph.minimal_loops() == []
    single = Graph([(A, B)])
    assert single.dual_adjacency == {single.edges[0]: []}
    assert single.edges_at(C) == []


@pytest.mark.parametrize("planar", [False, True])
def test_dual_is_the_line_graph_and_positions_are_edge_midpoints(planar):
    graph = Graph([(A, B), (B, A), (C, B), (D, C)], is_planar=planar)
    expected = {
        frozenset((a, b))
        for a, b in combinations(graph.edges, 2)
        if set(a.vertices).intersection(b.vertices)
    }
    assert len(graph.dual_edges) == graph.n_dual_edges == len(expected)
    assert {frozenset(pair) for pair in graph.dual_edges} == expected
    assert graph.n_dual_vertices == graph.n_edges
    for edge in graph.edges:
        neighbours = [
            other for other in graph.edges if frozenset((edge, other)) in expected
        ]
        assert set(graph.dual_adjacency[edge]) == set(neighbours)
        assert len(graph.dual_adjacency[edge]) == len(neighbours)
        dimensions = 2 if planar else 3
        start = np.array(edge.start.as_tuple()[:dimensions])
        end = np.array(edge.end.as_tuple()[:dimensions])
        np.testing.assert_array_equal(graph.graph_positions[edge.start], start)
        np.testing.assert_array_equal(
            graph.dual_graph_positions[edge], (start + end) / 2
        )


def test_self_loop_is_incident_once_in_each_direction_and_has_a_distinct_dual_neighbour():
    graph = Graph([(A, A), (A, B)])
    loop, link = graph.edges
    assert graph.edges_to(A) == [loop]
    assert graph.edges_from(A) == [loop, link]
    assert graph.edges_at(A) == [loop, link]
    assert graph.dual_adjacency[loop] == [link]
    assert graph.dual_adjacency[link] == [loop]
    assert {frozenset(pair) for pair in graph.dual_edges} == {frozenset((loop, link))}
    assert Graph([(A, A)]).dual_edges == []


def test_star_has_a_dual_triangle_without_a_primal_plaquette():
    graph = Graph([(B, A), (A, C), (A, D)])
    assert graph.minimal_loops() == []
    (dual_walk,) = graph.minimal_dual_loops()
    (indices,) = graph.minimal_dual_loops(edge_rep=True)
    (dressed,) = graph.dressed_minimal_dual_loops()
    assert {a for a, _, _ in indices} == {0, 1, 2}
    assert [b for _, b, _ in indices] == [a for a, _, _ in indices[1:] + indices[:1]]
    assert [(graph.edges[a], graph.edges[b], k) for a, b, k in indices] == dual_walk
    for (a, b, key), (traversal, dressing) in zip(dual_walk, dressed, strict=True):
        assert traversal == (a, b, key)
        assert dressing == {
            "type": "creation" if (a, b) in graph.dual_edges else "annihilation",
            "key": key,
        }
    indices.clear()
    dual_walk.clear()
    assert len(graph.minimal_dual_loops()[0]) == 3
