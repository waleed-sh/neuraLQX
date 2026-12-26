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


"""Extend the symbolic language with a graph-based bond iterator.

Every unordered pair of incident edges contributes once to a repulsive
interaction. Compare two configurations with the same particle count
but different numbers of contacts on a ladder.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


@s.register()
class DualBonds(s.AbstractIteratorClause):
    """Bind i and j to a pair of neighbouring link indices."""

    # Make the clause available on the operator builder.
    clause_name = "for_each_dual_bond"

    def build_iterator(self, hilbert):
        # Resolve the original graph at operator construction time.
        graph = hilbert.graph
        # Order the endpoints so every dual bond enters only once.
        bonds = [
            (i, graph.edge_to_index(other))
            for i, edge in enumerate(graph.edges)
            for other in graph.dual_adjacency[edge]
            if i < graph.edge_to_index(other)
        ]
        # Expose the endpoint labels to the symbolic coefficient.
        return ("i", "j"), sorted(bonds)


def main():
    # Put a binary occupation on each link of two adjacent squares.
    graph = nqx.graph.Grid2D(2, 3)
    # Use zero and one as the local occupation numbers.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 2))
    # Assign unit cost to each occupied pair sharing a vertex.
    interaction = (
        s.SymbolicOperatorBuilder(space, "contacts", hermitian=True)
        .for_each_dual_bond()
        .emit(matrix_element=s.site("i").value * s.site("j").value)
        .compile()
    )

    # Enumerate the finite basis to study all three-particle arrangements.
    basis = space.all_states(max_states=128)
    # Retain states with exactly three occupied links.
    triples = basis[basis.sum(axis=1) == 3]
    # Evaluate the interaction without creating a dense matrix.
    _, contributions = interaction.get_conn_padded(triples)
    # Count configurations by their total number of contacts.
    levels, counts = np.unique(contributions.sum(axis=-1), return_counts=True)
    # Resolve the minimum-energy packing and all excited arrangements.
    for cost, count in zip(levels, counts, strict=True):
        # Energies are in units of one contact penalty.
        print(f"contact energy = {cost:.0f}   arrangements = {count}")


if __name__ == "__main__":
    main()
