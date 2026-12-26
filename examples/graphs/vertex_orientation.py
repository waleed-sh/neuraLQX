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


"""Measure the handedness of edge triples at a spatial vertex.

The volume construction is sensitive to the orientation of tangents.
Flatten the fourth edge into the xy plane and then reverse its height
to see which contributions vanish or change sign.
"""

from itertools import combinations

import neuralqx as nqx


def main():
    # Place the common vertex at the origin.
    origin = (0, 0, 0)

    # Keep the three coordinate axes fixed throughout the deformation.
    axes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]

    # Label the columns by triples of incident edge indices.
    triples = list(combinations(range(4), 3))
    # Use one column per triple in lexicographic order.
    print("height   ", *triples)

    # Move the last endpoint from above to below the xy plane.
    for height in (1, 0, -1):
        # Create a spatial graph with four outgoing tangents.
        graph = nqx.graph.Graph(
            [(origin, end) for end in [*axes, (1, 1, height)]], is_planar=False
        )
        # Read the orientation table at the common endpoint.
        signs = graph.signs[graph.edges[0].start]
        # Preserve the order of the edges in each triple.
        values = [signs[tuple(graph.edges[i] for i in triple)] for triple in triples]
        # A zero indicates coplanar tangents.
        print(f"{height:6d}", *(f"{value:9d}" for value in values))


if __name__ == "__main__":
    main()
