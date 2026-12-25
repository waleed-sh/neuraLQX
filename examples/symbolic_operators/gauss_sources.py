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


"""Measure the charge at every vertex of an electric string.

Build a local operator by iterating over incoming and outgoing links.
The divergence convention below counts outward flux as positive.
"""

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Occupy four consecutive links and leave the two outer links empty.
    string = jnp.array([0, 1, 1, 1, 1, 0], dtype=space.dtype)

    # Assemble the divergence only where the string can end or pass through.
    for vertex in graph.vertices[1:-1]:
        # Bind graph edges directly in two signed symbolic sums.
        divergence = (
            s.SymbolicOperatorBuilder(space, "divergence", hermitian=True)
            .for_each("out", over=graph.edges_from(vertex))
            .emit(matrix_element=s.site("out").value)
            .for_each("in", over=graph.edges_to(vertex))
            .emit(matrix_element=-s.site("in").value)
            .compile(deduplicate_connected_components=False)
        )
        # Combine the diagonal terms of this vertex.
        _, contributions = divergence.get_conn_padded(string)
        # Opposite signs identify the source and sink.
        print(f"x = {vertex.x:g}   charge = {contributions.sum():+.0f}")


if __name__ == "__main__":
    main()
