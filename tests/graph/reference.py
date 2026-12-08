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


"""Small independent graph references for the scientific tests."""

from collections import Counter
from itertools import combinations

import networkx as nx


def edge_id(start, end, key):
    """A physical link is independent of traversal direction."""
    return frozenset((tuple(start), tuple(end))), key


def circuit_sets(edges, *, include_self=True):
    """Enumerate edge subsets. A connected 2-regular subgraph is one circuit."""
    found = set()
    for size in range(1 if include_self else 2, len(edges) + 1):
        for subset in combinations(edges, size):
            degrees = Counter(v for start, end, _ in subset for v in (start, end))
            if all(degree == 2 for degree in degrees.values()):
                support = nx.Graph()
                support.add_edges_from((a, b) for a, b, _ in subset)
                if nx.is_connected(support):
                    found.add(frozenset(edge_id(*edge) for edge in subset))
    return found


def observed_circuits(loops):
    """Verify closure, simplicity and uniqueness before forgetting traversal order."""
    result = set()
    for loop in loops:
        starts = [edge.start for edge in loop]
        assert [edge.end for edge in loop] == starts[1:] + starts[:1]
        assert len(set(starts)) == len(loop)
        links = frozenset(edge_id(edge.start, edge.end, edge.key) for edge in loop)
        assert len(links) == len(loop)
        assert links not in result, f"repeated traversal of {links}"
        result.add(links)
    return result


def oriented_flux_sector():
    """Enumerate the two independent ternary fluxes of an oriented dipole."""
    from itertools import product

    import numpy as np

    from neuralqx.graph import Graph
    from neuralqx.hilbert import U1GaugeInvariantHilbert

    # Three parallel physical links with orientations +, -, + from a to b.
    a, b = (0, 0, 0), (2, 0, 0)
    graph = Graph([(a, b), (b, a), (a, b)])
    space = U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=1, auto_constraint=True
    )
    states = np.array(list(product((-1, 0, 1), repeat=3)), dtype=np.int32)
    allowed = (states[:, 0] - states[:, 1] + states[:, 2]) % 3 == 0
    return space, states, allowed
