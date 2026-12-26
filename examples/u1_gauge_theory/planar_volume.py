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


"""Rotate one internal flux at a planar vertex in the U(1)³ model.

Two unit charges on different edges can be parallel or orthogonal in
the internal space. The planar volume measures their cross product
and includes both orderings of the incident edges.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Form a triangle with two independent tangents at the origin.
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    # Create the spatially planar graph for the 2+1 model.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, a)], is_planar=True)
    # Place three charge components on every link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    # Select the volume at the origin.
    model = nqx.lqx.LqxWCL3D(space)
    # Keep the geometry fixed while changing internal charges.
    volume = model.get_volume(graph.edges[0].start)

    # Fix the first edge along the first internal axis.
    first = [1, 0, 0]
    # Vary the flux on the other incident edge.
    for last in ([1, 0, 0], [0, 1, 0], [1, 1, 0], [0, 1, 2]):
        # Pack three component vectors using the Hilbert space layout.
        network = space.flatten(edges=jnp.array([first, [0, 0, 0], last]))
        # Read the volume eigenvalue in this charge network.
        _, elements = volume.get_conn_padded(network)
        # Relate the eigenvalue to the components transverse to the first flux.
        print(f"second flux = {last}   planar volume = {elements.sum():.5f}")


if __name__ == "__main__":
    main()
