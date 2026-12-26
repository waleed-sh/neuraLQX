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
from itertools import combinations_with_replacement

import networkx as nx
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from neuralqx.graph import Graph
from neuralqx.graph import utils

from .reference import circuit_sets
from .reference import edge_id
from .reference import observed_circuits

POINTS = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 1, 0))


@st.composite
def small_multigraph(draw):
    pairs = list(combinations_with_replacement(POINTS[:4], 2))
    # Distinct keyed links can occupy the same segment in either direction.
    links = draw(
        st.lists(
            st.tuples(st.sampled_from(pairs), st.integers(0, 2)),
            max_size=7,
            unique=True,
        )
    )
    directions = draw(st.lists(st.booleans(), min_size=len(links), max_size=len(links)))
    return [
        (b, a, key) if reverse else (a, b, key)
        for ((a, b), key), reverse in zip(links, directions, strict=True)
    ]


@given(small_multigraph(), st.integers(0, 5))
def test_all_keyed_circuits_match_connected_edge_subsets(edges, bound):
    graph = Graph(edges, is_planar=True)
    expected = circuit_sets(edges)
    loops = graph.all_loops()
    assert observed_circuits(loops) == expected
    assert [len(loop) for loop in loops] == sorted(map(len, expected))
    assert observed_circuits(graph.all_loops(bound)) == {
        c for c in expected if len(c) <= bound
    }
    assert graph.all_loops(np.int32(bound)) == [
        loop for loop in loops if len(loop) <= bound
    ]
    reoriented = Graph([(b, a, k) for a, b, k in reversed(edges)], is_planar=True)
    assert reoriented.all_loops() == loops


@given(small_multigraph())
def test_minimal_loops_are_all_and_only_global_girth_circuits(edges):
    graph = Graph(edges, is_planar=True)
    expected = circuit_sets(edges, include_self=False)
    girth = min(map(len, expected), default=0)
    shortest = {c for c in expected if len(c) == girth}
    assert observed_circuits(graph.minimal_loops()) == shortest
    assert graph.n_minimal_loops == len(shortest)


def test_parallel_links_dominate_shortest_cycles_in_other_components():
    a, b, c, d, e = POINTS
    edges = [
        (a, b, 2),
        (b, a, 5),
        (a, b, 9),
        (c, d, 0),
        (d, e, 0),
        (e, c, 0),
        (e, e, 4),
    ]
    graph = Graph(edges)
    expected = circuit_sets(edges)
    assert sorted(map(len, expected)) == [1, 2, 2, 2, 3]
    assert observed_circuits(graph.minimal_loops()) == {
        s for s in expected if len(s) == 2
    }
    assert observed_circuits(graph.all_loops()) == expected


def test_two_self_loops_are_separate_one_edge_circuits():
    a = POINTS[0]
    graph = Graph([(a, a, 3), (a, a, 9)])
    assert len(graph.all_loops(1)) == 2
    assert graph.minimal_loops() == []


@pytest.mark.integration
def test_real_triangle_survives_self_loops_in_both_hilbert_plaquette_tables():
    from neuralqx.hilbert.su2.metadata import graph_loop_edge_indices
    from neuralqx.hilbert.u1.proposals.loops import graph_plaquettes

    a, b, c = POINTS[:3]
    graph = Graph([(a, a, 3), (a, a, 9), (a, b, 0), (b, c, 0), (c, a, 0)])
    assert [len(loop) for loop in graph.all_loops()] == [1, 1, 3]
    for metadata in (graph_plaquettes, graph_loop_edge_indices):
        (triangle,) = metadata(graph)
        assert sorted(triangle) == [2, 3, 4]


@pytest.mark.parametrize(
    ("length", "exception"), [(True, TypeError), (2.5, TypeError), (-1, ValueError)]
)
def test_invalid_cycle_bound(length, exception):
    graph = Graph([])
    for enumerate_loops in (graph.all_loops, graph.all_dressed_loops):
        with pytest.raises(exception, match="length"):
            enumerate_loops(length)


def test_generic_keyed_cycles_preserve_labels_and_rotate_only_closed_walks():
    a, b, c = ("v", 1), ("v", 2), "third"
    triangle = [(a, b, 5), (b, c, 2), (c, a, 11)]
    rotated = utils.canonical_rotate(triangle)
    assert rotated in [triangle[i:] + triangle[:i] for i in range(3)]
    assert utils.canonical_rotate(triangle[1:] + triangle[:1]) == rotated
    assert utils.canonical_rotate(triangle[:2]) == triangle[:2]
    assert utils.canonical_rotate([]) == []
    (circuit,) = utils.minimal_raw_cycles(triangle)
    assert {key for _, _, key in circuit} == {2, 5, 11}
    assert [end for _, end, _ in circuit] == [
        start for start, _, _ in circuit[1:] + circuit[:1]
    ]


def test_bounded_request_does_not_start_an_unbounded_cycle_search(monkeypatch):
    simple_cycles = nx.simple_cycles

    def bounded_only(graph, length_bound=None):
        assert (
            length_bound is not None and length_bound <= 3
        ), "unbounded simple-cycle enumeration"
        return simple_cycles(graph, length_bound=length_bound)

    monkeypatch.setattr(nx, "simple_cycles", bounded_only)
    vertices = [(i, 0, 0) for i in range(6)]
    graph = Graph(list(combinations(vertices, 2)), is_planar=True)
    # Every three vertices of a complete graph determine one triangle.
    assert len(graph.all_loops(3)) == 20
    assert len(graph.minimal_loops()) == 20


def test_dressed_loops_are_oriented_charge_updates_with_zero_divergence():
    a, b, c = POINTS[:3]
    graph = Graph([(a, b, 5), (b, a, 7), (c, b, 0), (a, c, 0), (c, c, 2)])
    boundary = np.zeros((graph.n_vertices, graph.n_edges), dtype=int)
    for col, edge in enumerate(graph.edges):
        boundary[graph.vertices.index(edge.start), col] -= 1
        boundary[graph.vertices.index(edge.end), col] += 1
    for plain, dressed in (
        (graph.all_loops(3), graph.all_dressed_loops(3)),
        (graph.minimal_loops(), graph.dressed_minimal_loops()),
    ):
        assert [loop.edges for loop in dressed] == [loop.edges for loop in plain]
        for loop in dressed:
            shift = np.zeros(graph.n_edges, dtype=int)
            for edge, metadata in loop.dressed_edges:
                i = graph.edge_to_index(edge)
                assert metadata["key"] == edge.key
                assert metadata["type"] == (
                    "creation" if edge == graph.edges[i] else "annihilation"
                )
                shift[i] += 1 if metadata["type"] == "creation" else -1
            np.testing.assert_array_equal(boundary @ shift, np.zeros(graph.n_vertices))
        assert all(loop.dressing is None for loop in plain)
        dressed[0].dressing = None
    assert graph.dressed_minimal_loops()[0].dressing is not None


@pytest.mark.slow
def test_girth_on_every_simple_graph_on_five_labelled_vertices():
    links = [(a, b, 0) for a, b in combinations(POINTS, 2)]
    # Every circuit in a subgraph is also a circuit in the complete graph.
    complete_circuits = circuit_sets(links)
    for mask in range(1 << len(links)):
        edges = [edge for i, edge in enumerate(links) if mask & (1 << i)]
        present = {edge_id(*edge) for edge in edges}
        circuits = [c for c in complete_circuits if c <= present]
        girth = min(map(len, circuits), default=0)
        graph = Graph(edges, is_planar=True)
        assert observed_circuits(graph.minimal_loops()) == {
            c for c in circuits if len(c) == girth
        }, edges
