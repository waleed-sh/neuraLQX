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


import random
from itertools import permutations

import numpy as np
import pytest

from neuralqx.graph import Graph

ORIGIN = (0, 0, 0)


def test_embedding_preserves_labelled_topology_without_consuming_global_rng():
    edges = [((2, 1, -1), ORIGIN, 8), (ORIGIN, (3, 0, 0), 2), (ORIGIN, (2, 1, -1), 5)]
    state = random.getstate()
    graph = Graph(edges, random_embedding=True, random_embedding_seed="geometry")
    repeated = Graph(
        list(reversed(edges)), random_embedding=True, random_embedding_seed="geometry"
    )
    shifted = Graph(
        edges,
        random_embedding=True,
        random_embedding_seed="geometry",
        random_embedding_mean=3,
    )
    other = Graph(edges, random_embedding=True, random_embedding_seed=931)
    assert state == random.getstate()
    assert graph.embedding_map == repeated.embedding_map
    assert graph.embedding_map != other.embedding_map
    assert len(set(graph.embedding_map.values())) == graph.n_vertices
    assert graph.original_edges == Graph(edges).edges
    assert Graph(edges).embedding_map == {}
    for before, after in zip(graph.original_edges, graph.edges, strict=True):
        assert after.vertices == (
            graph.embedding_map[before.start],
            graph.embedding_map[before.end],
        )
        assert after.key == before.key
    for original, embedded in graph.embedding_map.items():
        np.testing.assert_allclose(
            shifted.embedding_map[original].as_tuple(),
            np.array(embedded.as_tuple()) + 3,
        )
    with pytest.raises(ValueError, match="non-planar"):
        Graph(edges, is_planar=True, random_embedding=True)


@pytest.mark.parametrize("incoming", [False, True])
def test_planar_signs_follow_clockwise_order_and_stored_orientation(incoming):
    # In clockwise order from +x the four spokes are east, south, west, north.
    spokes = [(1, 0, 0), (0, -2, 0), (-4, 0, 0), (0, 3, 0)]
    directions = [-1 if incoming and i % 2 else 1 for i in range(4)]
    graph = Graph(
        [
            (ORIGIN, v) if d == 1 else (v, ORIGIN)
            for v, d in zip(spokes, directions, strict=True)
        ],
        is_planar=True,
    )
    centre = next(v for v in graph.vertices if v.as_tuple() == ORIGIN)
    table = graph.signs[centre]
    assert len(table) == 12
    for i, j in permutations(range(4), 2):
        expected = (-1 if i < j else 1) * directions[i] * directions[j]
        assert table[graph.edges[i], graph.edges[j]] == expected
    assert all(graph.signs[v] == {} for v in graph.vertices if v != centre)


@pytest.mark.parametrize(
    "matrix",
    [
        np.eye(3, dtype=int),
        np.array([[0, -2, 1], [1, 0, 0], [0, 0, 3]]),
        np.diag([-2, 3, 1]),
    ],
    ids=["identity", "rotation-shear-scale", "reflection"],
)
@pytest.mark.parametrize("reverse", [False, True])
def test_spatial_signs_are_oriented_volumes_of_outward_tangents(matrix, reverse):
    offset = np.array([4, -2, 3])
    tangents = np.array([(1, 0, 0), (0, 1, 0), (0, 0, 1), (2, -3, 0)]) @ matrix.T
    edges = [(tuple(offset), tuple(offset + t)) for t in tangents]
    graph = Graph([(b, a) for a, b in edges] if reverse else edges)
    centre = next(v for v in graph.vertices if v.as_tuple() == tuple(offset))
    table = graph.signs[centre]
    for indices in permutations(range(4), 3):
        # The integer determinant is exact after rounding at this small scale.
        volume = round(np.linalg.det(tangents[list(indices)]))
        assert table[tuple(graph.edges[i] for i in indices)] == np.sign(volume)


def test_parallel_tangent_perturbations_distinguish_keys_reproducibly():
    links = [(ORIGIN, (1, 0, 0), k) for k in (3, 7)] + [(ORIGIN, (0, 0, 1), 4)]
    graph = Graph(links)
    centre = graph.edges[0].start
    a, b, c = graph.edges
    sign = graph.signs[centre][a, b, c]
    assert abs(sign) == 1
    assert graph.signs[centre][b, a, c] == -sign
    assert Graph(list(reversed(links))).signs == graph.signs


@pytest.mark.parametrize("planar", [False, True])
def test_zero_length_tangent_has_zero_orientation(planar):
    graph = Graph(
        [(ORIGIN, ORIGIN), (ORIGIN, (2, 0, 0)), (ORIGIN, (0, 1, 0))], is_planar=planar
    )
    loop = graph.edges[0]
    table = graph.signs[loop.start]
    entries = [sign for incident, sign in table.items() if loop in incident]
    assert entries and set(entries) == {0}


def test_dual_signs_use_midpoints_as_the_dual_geometry():
    graph = Graph(
        [(ORIGIN, v) for v in ((2, 0, 0), (0, 3, 0), (0, 0, 4), (-1, -1, -1))]
    )
    for vertex, signs in graph.dual_signs.items():
        origin = np.asarray(graph.dual_graph_positions[vertex])
        assert len(signs) == 6
        for triple, actual in signs.items():
            neighbours = [b if a == vertex else a for a, b, _ in triple]
            vectors = [
                np.asarray(graph.dual_graph_positions[n]) - origin for n in neighbours
            ]
            assert actual == np.sign(np.linalg.det(vectors))
