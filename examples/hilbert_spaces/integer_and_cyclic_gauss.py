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


"""Distinguish integer charge conservation from cyclic conservation.

On three parallel links the integer imbalance can equal a whole period.
These extra configurations obey the finite cyclic Gauss relation. Count
their contribution as the charge cutoff grows.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Use a pair of vertices joined by three independently keyed links.
    a, b = (0, 0, 0), (1, 0, 0)
    # Orient one link from a to b and the other two in the reverse direction.
    graph = nqx.graph.Graph([(a, b, 0), (b, a, 1), (b, a, 2)], is_planar=True)

    # Impose ordinary integer balance at a, which also fixes the balance at b.
    balance = nqx.hilbert.LinearConstraint(
        sites=((0, 1, 2),), weights=((1, -1, -1),), targets=(0,)
    )

    # Increase the period of the cyclic theory while keeping the graph fixed.
    for cutoff in (1, 2, 3, 4):
        # Create the unrestricted charge basis at this cutoff.
        space = nqx.hilbert.U1Hilbert(graph, cutoff=cutoff)
        # Solve the modular equations for the same graph.
        cyclic = nqx.hilbert.U1GaugeInvariantHilbert(
            graph, cutoff=cutoff, auto_constraint=True
        )
        # Enumerate at most nine cubed states.
        basis = space.all_states(max_states=729)
        # Count states for which the integer imbalance is exactly zero.
        integer_count = np.count_nonzero(balance(basis))
        # Count the additional states with nonzero imbalance divisible by the period.
        wrapped = np.count_nonzero(cyclic.is_valid(basis)) - integer_count
        # Compare the sectors at the current cutoff.
        print(
            f"Q = {cutoff}   integer = {integer_count:3d}   wrapped = {wrapped:3d}   cyclic = {cyclic.dimension:3d}"
        )


if __name__ == "__main__":
    main()
