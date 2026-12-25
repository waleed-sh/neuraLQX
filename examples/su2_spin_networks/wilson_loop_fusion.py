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


"""Fuse fundamental SU(2) Wilson loops on a single square.

One loop on the vacuum carries spin one half. A second loop can recouple
to spin zero or spin one. The cutoff here also retains spin three halves
so that a third insertion can reach both allowed branches.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Create a single closed path with bivalent vertices.
    graph = nqx.graph.Grid2D(2, 2)
    # Keep all doubled spins through three in the exact singlet basis.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=3, exact=True)
    # Select the fundamental representation for the Wilson loop.
    model = nqx.lqx.LqxSU2(space)
    # Follow the oriented square once.
    loop = graph.dressed_minimal_loops()[0]
    # Materialise the loop operator in this four-dimensional basis.
    wilson = np.asarray(model.get_holonomy(loop).to_dense())

    # At a bivalent singlet vertex the two incident spins agree.
    spins = np.asarray(space.edge_spins(space.all_states()))[:, 0] / 2
    # Prepare the spin-zero vacuum in basis order.
    psi = (spins == 0).astype(float)
    # Apply the Wilson loop successively without renormalising the coefficients.
    for insertions in (1, 2, 3):
        # Matrix multiplication here acts on a ket.
        psi = wilson @ psi
        # Keep only the spin sectors with nonzero amplitude.
        active = np.flatnonzero(np.abs(psi) > 1e-10)
        # Display the fusion amplitudes in the library's basis convention.
        print(
            f"{insertions} loop insertions",
            {float(spins[i]): round(float(psi[i].real), 5) for i in active},
        )


if __name__ == "__main__":
    main()
