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


"""Resolve oriented cycles and enumerate the minimal loops of a vertex regulator."""

from __future__ import annotations

from collections import deque
from functools import cache
from itertools import combinations

from neuralqx.utils.errors import NeuralqxMemoryError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError

from .._tables import require_su2
from .._tables import vertex_data


def resolve_cycle(hilbert, loop):
    """Return edge sites, traversal signs and vertex positions in loop order.

    An empty loop yields three empty tuples. A directed first edge fixes the
    starting vertex. For an index, either endpoint may start the traversal.
    """
    require_su2(hilbert)
    raw = tuple(loop.edges if hasattr(loop, "edges") else loop)
    if not raw:
        return (), (), ()
    if any(isinstance(edge, bool) for edge in raw):
        raise NeuralqxTypeError("Edge indices must not be bool.")
    indices = tuple(hilbert.edge_to_site(e) for e in raw)
    if len(set(indices)) != len(indices):
        raise NeuralqxValueError(
            "A Wilson loop must be a simple closed path with distinct edges."
        )
    edges = tuple(hilbert.graph.edges[e] for e in indices)
    starts = (raw[0].start,) if hasattr(raw[0], "start") else edges[0].vertices
    for start in starts:
        current = start
        vertices, directions = [], []
        for edge in edges:
            vertices.append(current)
            if current == edge.start:
                current = edge.end
                directions.append(1)
            elif current == edge.end:
                current = edge.start
                directions.append(-1)
            else:
                break
        else:
            if current == start and len(set(vertices)) == len(vertices):
                positions = tuple(hilbert.metadata.vertex_index[v] for v in vertices)
                return indices, tuple(directions), positions
    raise NeuralqxValueError("Loop edges must form an ordered simple closed path.")


def minimal_vertex_loops(hilbert, vertex, *, max_loops=100_000):
    """Enumerate the full minimal-loop regulator for one graph vertex.

    Args:
        hilbert: Gauge invariant SU(2) Hilbert space supplying the graph.
        vertex: Identifier or layout position of the base vertex.
        max_loops: Inclusive limit on the number of loops across all edge pairs.

    Returns:
        Tuples of edge sites, traversal signs, vertex positions and weights.
        For each unordered pair of incident legs, the weights average over
        all shortest paths between their other endpoints after removing the
        base vertex. Parallel edges give a two-edge loop.

    Raises:
        MemoryError: The complete regulator exceeds the loop limit.
    """
    v, incident, _, _ = vertex_data(hilbert, vertex)
    graph = hilbert.graph
    base = hilbert.layout.vertex_ids[v]
    adjacency = {node: [] for node in graph.vertices if node != base}
    for idx, edge in enumerate(graph.edges):
        if base in edge.vertices:
            continue
        adjacency[edge.start].append((edge.end, idx, 1))
        adjacency[edge.end].append((edge.start, idx, -1))
    result = []
    for first, last in combinations(incident, 2):
        e, f = graph.edges[first], graph.edges[last]
        start = e.end if e.start == base else e.start
        target = f.end if f.start == base else f.start
        distances = {start: 0}
        parents = {start: []}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            for neighbor, edge, direction in adjacency[node]:
                distance = distances[node] + 1
                if neighbor not in distances:
                    distances[neighbor] = distance
                    parents[neighbor] = []
                    queue.append(neighbor)
                # Keep every predecessor at the shortest distance. Choosing
                # just the first would drop tied paths from the regulator.
                if distances[neighbor] == distance:
                    parents[neighbor].append((node, edge, direction))
        if target not in distances:
            continue

        @cache
        def count_paths(node, start=start, parents=parents):
            if node == start:
                return 1
            return sum(count_paths(previous) for previous, _, _ in parents[node])

        # Count on the predecessor graph before expanding it into edge tuples.
        if len(result) + count_paths(target) > max_loops:
            raise NeuralqxMemoryError(
                "The complete minimal-loop set exceeds max_loops. Construction requires the full regulator."
            )

        def trace(node, start=start, parents=parents):
            if node == start:
                return [((), (), (start,))]
            return [
                ((*edges, edge), (*directions, direction), (*nodes, node))
                for previous, edge, direction in parents[node]
                for edges, directions, nodes in trace(previous)
            ]

        paths = trace(target)
        for edges, directions, nodes in paths:
            loop_edges = (first, *edges, last)
            loop_directions = (
                1 if e.start == base else -1,
                *directions,
                -1 if f.start == base else 1,
            )
            vertices = (v, *(hilbert.metadata.vertex_index[node] for node in nodes))
            result.append((loop_edges, loop_directions, vertices, 1 / len(paths)))
    return tuple(result)
