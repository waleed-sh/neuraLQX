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


"""Count how many spin networks share the same K5 edge colouring.

At cutoff j = 1/2 each four-valent vertex with four nonzero spins has
two singlet channels. Different channel choices can therefore describe
distinct basis states with identical areas.
"""

from collections import Counter

import numpy as np

import neuralqx as nqx


def main():
    # Connect each of the five vertices to the other four.
    graph = nqx.graph.K5Graph()
    # Enumerate the gauge invariant basis at the smallest nontrivial cutoff.
    space = nqx.hilbert.SU2Hilbert(
        graph, two_j_max=1, exact=True, max_exact_states=1000
    )
    # Obtain the complete spin network labels, including vertex channels.
    basis = space.all_states(max_states=1000)
    # Group rows by the ten doubled edge spins alone.
    colourings, multiplicities = np.unique(
        space.edge_spins(basis), axis=0, return_counts=True
    )

    # Compare the number of edge assignments with the full Hilbert space dimension.
    print(f"{len(colourings)} edge colourings give {space.dimension} spin networks")
    # Collect the colourings with equal numbers of admissible intertwiners.
    for multiplicity, count in sorted(Counter(multiplicities).items()):
        # Each colouring contributes one basis vector per channel assignment.
        print(f"{count:3d} colourings with {multiplicity:2d} channel assignments each")


if __name__ == "__main__":
    main()
