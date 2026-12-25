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


"""Compare two-link strings with and without a common endpoint.

Build a graph neural network on the dual of K5. With node embeddings
disabled, the network shares its processing across links. Compare the
Born weight per configuration in the two geometric classes.
"""

from itertools import combinations

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Use zero and one as the local occupation numbers.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 2))
    # Translate the line graph into pairs of feature indices.
    neighbours = [
        (i, j)
        for i, edge in enumerate(graph.edges)
        for j in range(i + 1, graph.n_edges)
        if graph.edges[j] in graph.dual_adjacency[edge]
    ]
    # Share node features across all ten links.
    model = nqx.nn.GNN(
        graph.n_edges,
        neighbours,
        node_features=1,
        width=12,
        depth=2,
        node_embeddings=False,
        rngs=6,
    )
    # List every possible pair of occupied links.
    pairs = list(combinations(range(graph.n_edges), 2))
    # Put unit occupation on the selected pair in each row.
    patterns = jnp.eye(graph.n_edges, dtype=space.dtype)[jnp.array(pairs)].sum(axis=1)
    # Condition the neural state on having exactly two occupied links.
    weights = jax.nn.softmax(2 * model(patterns).real)
    # Classify pairs by whether their links touch.
    touching = jnp.array([pair in neighbours for pair in pairs])
    # Remove the multiplicity of each class by reporting the mean per pattern.
    print(
        f"Shared endpoint = {weights[touching].mean():.7f}   disjoint = {weights[~touching].mean():.7f}"
    )


if __name__ == "__main__":
    main()
