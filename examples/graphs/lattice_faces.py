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


"""Compare elementary loops with composite circuits on three lattices.

The number of independent circulations on a connected graph is E - V + 1.
A single circuit can enclose several faces, so counting all short circuits
can give a larger answer.
"""

from collections import Counter

import neuralqx as nqx


def main():
    # Build a triangular patch with open boundaries.
    triangles = nqx.graph.TriangularLatticeGraph(3, 4)
    # Create a strip of square plaquettes with the same boundary convention.
    squares = nqx.graph.Grid2D(2, 4)
    # Join two hexagons along a common edge.
    hexagons = nqx.graph.HexagonalLatticeGraph(1, 2)

    # Compare the three tilings at a common maximum circuit length.
    for name, graph in [
        ("triangular", triangles),
        ("square", squares),
        ("hexagonal", hexagons),
    ]:
        # Subtract the independent vertex conservation laws.
        rank = graph.n_edges - graph.n_vertices + 1
        # Group distinct circuits by perimeter, including composite loops.
        perimeters = Counter(loop.length for loop in graph.all_loops(length=10))
        # Report both the cycle rank and the short circuit distribution.
        print(
            f"{name:10}  independent cycles = {rank}   counts by length = {dict(sorted(perimeters.items()))}"
        )


if __name__ == "__main__":
    main()
