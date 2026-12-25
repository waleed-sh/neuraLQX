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
disabled, the network shares its processing across links. Fit a two-body
distribution in which a touching pair has twice the probability of a
disjoint pair. Can message passing distinguish these geometries?
"""

from itertools import combinations

import jax.numpy as jnp
import optax
from flax import nnx

import jax
import neuralqx as nqx


def pair_loss(model, patterns, target):
    """Fit the conditional distribution in the two-link sector."""
    # Normalise over the 45 allowed patterns in this sector.
    log_weights = jax.nn.log_softmax(2 * model(patterns).real)
    # Average the negative log likelihood with the prescribed weights.
    return -jnp.sum(target * log_weights)


@nnx.jit
def fit_pairs(model, optimizer, patterns, target):
    """Apply one likelihood update to the shared graph features."""
    # Differentiate through the message-passing layers.
    gradient = nnx.grad(pair_loss)(model, patterns, target)
    # Keep Adam's moments between iterations.
    optimizer.update(model, gradient)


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
        complex_output=False,
        rngs=6,
    )
    # List every possible pair of occupied links.
    pairs = list(combinations(range(graph.n_edges), 2))
    # Put unit occupation on the selected pair in each row.
    patterns = jnp.eye(graph.n_edges, dtype=space.dtype)[jnp.array(pairs)].sum(axis=1)
    # Classify pairs by whether their links touch.
    touching = jnp.array([pair in neighbours for pair in pairs])
    # Give a pair with a shared endpoint twice the weight of a separated pair.
    preference = jnp.where(touching, 2.0, 1.0)
    # Divide by the total weight of all two-link patterns.
    target = preference / preference.sum()
    # Optimise the shared parameters without introducing site labels.
    optimizer = nnx.Optimizer(model, optax.adam(0.02), wrt=nnx.Param)
    # Follow the probability ratio at fixed particle number.
    for step in range(80):
        # Fit one batch containing every allowed pair.
        fit_pairs(model, optimizer, patterns, target)
        # Compare the first update with later stages of training.
        if step in (0, 19, 39, 79):
            # Condition the neural state on having exactly two occupied links.
            weights = jax.nn.softmax(2 * model(patterns).real)
            # Average per pattern to remove the unequal class multiplicities.
            ratio = weights[touching].mean() / weights[~touching].mean()
            # A ratio of two reproduces the prescribed attraction.
            print(f"Updates = {step + 1:2d}   shared / disjoint = {ratio:.5f}")


if __name__ == "__main__":
    main()
