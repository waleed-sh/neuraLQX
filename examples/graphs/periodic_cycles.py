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


"""Separate local squares from winding loops on a periodic lattice.

A path can return to its starting vertex after traversing the torus.
Count its signed steps on the covering square lattice to recover the
number of turns around each axis.
"""

from collections import Counter

import numpy as np

import neuralqx as nqx


def main():
    # Use a four-site period so a winding loop can be as short as a plaquette.
    length = 4

    # Build the square lattice with opposite sides identified.
    graph = nqx.graph.Grid2D(length, length, periodic=True)

    # Collect distinct four-edge circuits, including noncontractible ones.
    loops = [loop for loop in graph.all_loops(length=4) if loop.length == 4]

    # Count both traversal senses of a given winding in the same class.
    counts = Counter()

    # Lift each circuit to the infinite square lattice.
    for loop in loops:
        # Take the first four vertices, closing the path explicitly below.
        points = np.array(
            [vertex.as_tuple()[:2] for vertex in loop.vertices[:4]], dtype=int
        )
        # Include the last step back to the start.
        steps = np.roll(points, -1, axis=0) - points
        # Replace apparent jumps across the seam by unit displacements.
        lifted = (steps + length // 2) % length - length // 2
        # A net displacement of one period is one winding.
        winding = np.abs(lifted.sum(axis=0) // length)
        # Group loops by their two winding numbers.
        counts[tuple(winding.tolist())] += 1

    # Zero winding identifies the elementary squares at this length.
    for turns, count in sorted(counts.items()):
        # Report the two nonlocal families separately.
        print(f"|winding| = {turns}   loops = {count}")


if __name__ == "__main__":
    main()
