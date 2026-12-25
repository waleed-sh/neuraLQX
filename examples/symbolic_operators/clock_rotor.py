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


"""Thread a phase through a cyclic charge ladder.

The two directed shifts have complex conjugate coefficients. As the
total twist reaches pi the two lowest momentum sectors become degenerate.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Use a single link for the quantum rotor.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Represent the angle by a cyclic ladder of seven charge states.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=3)

    # Distribute a total twist evenly around the cycle.
    for twist in np.linspace(0, 2 * np.pi, 9):
        # One step accumulates one seventh of the full phase.
        phase = np.exp(1j * twist / space.local_size)
        # Use modular shifts so the final link crosses the cutoff.
        rotor = (
            s.SymbolicOperatorBuilder(space, "twisted_rotor", hermitian=True)
            .for_each_site("e")
            .emit(s.shift_mod("e", 1), matrix_element=-phase)
            .emit(s.shift_mod("e", -1), matrix_element=-phase.conjugate())
            .compile(deduplicate_connected_components=False)
        )
        # Extract the two lowest rotor energies at this twist.
        low = np.linalg.eigvalsh(rotor.to_dense())[:2]
        # Report the excitation gap in hopping units.
        print(
            f"twist / pi = {twist / np.pi:.2f}   energy = {low[0]:.5f}   gap = {low[1] - low[0]:.5f}"
        )


if __name__ == "__main__":
    main()
