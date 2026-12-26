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


"""Scan the coupling of a bounded U(1) Kogut-Susskind plaquette.

In lattice units the electric term has coefficient g²/2 and the magnetic
term has coefficient 1/g². Restrict the exact calculation to circulating
fluxes and follow their ground-state variance as g increases.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)

    # Sum the squared electric fluxes before applying the coupling.
    electric = (
        s.SymbolicOperatorBuilder(space, "electric", hermitian=True)
        .for_each_site("e")
        .emit(matrix_element=s.site("e").value.pow(2))
        .compile(deduplicate_connected_components=False)
    )

    # A closed loop changes all four charges in the same direction.
    up = s.shift(0, 1).shift(1, 1).shift(2, 1).shift(3, 1)
    # The reverse traversal lowers every charge in the row.
    down = s.shift(0, -1).shift(1, -1).shift(2, -1).shift(3, -1)
    # Keep both translations within the bounded flux interval.
    p, q, r, t = [s.site(i).value for i in range(4)]
    # Construct I - (U + U†)/2, omitting forbidden transitions at each end.
    magnetic = (
        s.SymbolicOperatorBuilder(space, "magnetic", hermitian=True)
        .globally()
        .emit(matrix_element=1)
        .emit_if((p < 2) & (q < 2) & (r < 2) & (t < 2), up, matrix_element=-0.5)
        .emit_if((p > -2) & (q > -2) & (r > -2) & (t > -2), down, matrix_element=-0.5)
        .compile(deduplicate_connected_components=False)
    )

    # The physical basis has a common flux on all four oriented links.
    flux = np.arange(-2, 3)
    # Locate this five-dimensional block in the product basis.
    indices = space.states_to_numbers(np.repeat(flux[:, None], 4, axis=1))
    # Retain the same block for both parts of the Hamiltonian.
    block = np.ix_(indices, indices)
    # Store the electric matrix once for the entire sweep.
    e2 = np.asarray(electric.to_dense())[block]
    # Store the magnetic matrix in the same ordering.
    b2 = np.asarray(magnetic.to_dense())[block]

    # Move from magnetic to electric dominance.
    for g in (0.4, 0.6, 0.8, 1.0, 1.4, 2.0):
        # Diagonalise the Hamiltonian at this coupling.
        levels, waves = np.linalg.eigh(0.5 * g**2 * e2 + b2 / g**2)
        # Charge reversal forces the mean flux to vanish.
        variance = np.abs(waves[:, 0]) ** 2 @ flux**2
        # Compare charge fluctuations with the excitation gap.
        print(
            f"g = {g:.1f}   flux variance = {variance:.5f}   gap = {levels[1] - levels[0]:.5f}"
        )


if __name__ == "__main__":
    main()
