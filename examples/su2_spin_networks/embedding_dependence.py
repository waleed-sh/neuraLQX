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


"""Change the embedding of K5 while keeping its spins fixed.

A surface area depends on the puncturing spins. The local volume also
depends on orientation signs. Compare the same channel state across
several reproducibly embedded copies of the graph.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Keep the edge colouring and channel convention fixed across embeddings.
    for seed in (2, 17, 731):
        # Draw new spatial tangents without changing which vertices are joined.
        graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=seed)
        # Use spin one half on every edge of the complete graph.
        space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1)
        # Choose the canonical channel completion for this colouring.
        basis_state = jnp.asarray(
            space.complete_channels_for_edges([1] * graph.n_edges)
        )
        # Construct geometry operators for the current embedding.
        model = nqx.lqx.LqxSU2(space)
        # Follow the same vertex index in every graph.
        vertex = graph.vertices[0]
        # Enclose that vertex with a four-puncture surface.
        _, area = model.get_area(graph.edges_at(vertex)).get_conn_padded(basis_state)
        # Extract the local volume row, which can include other channels.
        columns, values = model.get_volume(vertex).get_conn_padded(basis_state)
        # Keep only diagonal contributions for the expectation in a basis state.
        diagonal = jnp.all(columns == basis_state, axis=-1)
        # Compare the geometry in the model's unit flux scale.
        print(
            f"seed = {seed:3d}   area = {area.sum():.5f}   mean volume = {values[diagonal].sum().real:.5f}"
        )


if __name__ == "__main__":
    main()
