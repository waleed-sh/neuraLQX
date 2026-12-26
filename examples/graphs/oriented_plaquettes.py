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


"""Read the signed boundary of each face of a split square.

The diagonal belongs to both triangles. Its coefficient cancels when both
faces are traversed in the same sense, leaving the outer Wilson loop.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Label the corners counterclockwise from the lower left.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)

    # Create a graph with a counterclockwise boundary and one internal link.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a), (a, c)], is_planar=True)

    # Select the two triangular faces, excluding the enclosing square.
    faces = graph.all_dressed_loops(length=3)

    # Store the oriented flux change of each face in graph edge order.
    boundary = np.zeros((len(faces), graph.n_edges), dtype=int)

    # Translate each traversal direction into a signed link coefficient.
    for row, face in enumerate(faces):
        # Pair the physical edge with its direction along this loop.
        for edge, step in zip(face.edges, face.dressing, strict=True):
            # A creation step follows the stored orientation.
            boundary[row, graph.edge_to_index(edge)] = (
                1 if step["type"] == "creation" else -1
            )

        # Orient the face like the first outer edge it contains.
        boundary[row] *= boundary[row, np.flatnonzero(boundary[row])[0]]

    # Add the two boundaries to recover the circulation around the square.
    print("Face boundaries in order AB BC CD DA AC\n", boundary)
    # The final entry belongs to the diagonal.
    print("Outer boundary", boundary.sum(axis=0))


if __name__ == "__main__":
    main()
