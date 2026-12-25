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


"""Measure zero-temperature correlations in a transverse-field Ising chain.

The finite ground state respects spin inversion. Pair correlations reveal
ferromagnetic order even when the average spin vanishes.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Couple nearest neighbours ferromagnetically along the open chain.
    bonds = [(i, i + 1) for i in range(space.size - 1)]
    # Use unit coupling and a unit transverse field.
    hamiltonian = (
        s.SymbolicOperatorBuilder(space, "ising", hermitian=True)
        .for_each(("i", "j"), over=bonds)
        .emit(matrix_element=-s.site("i").value * s.site("j").value)
        .for_each_site("i")
        .emit(s.affine("i", scale=-1, bias=0), matrix_element=-1)
        .compile(deduplicate_connected_components=False)
    )

    # Obtain the ground vector in the Z basis.
    energy, vectors = np.linalg.eigh(hamiltonian.to_dense())
    # Convert amplitudes to probabilities for diagonal spin measurements.
    weights = np.abs(vectors[:, 0]) ** 2
    # Read all spin configurations in the same order as the matrix.
    spins = np.asarray(space.all_states())
    # Quote the energy per spin before resolving pair correlations.
    print(f"Energy per spin = {energy[0] / space.size:.6f}")
    # Average over all pairs at a fixed separation on the open chain.
    for r in range(1, space.size):
        # The number of available pairs decreases towards the system size.
        correlation = weights @ (spins[:, :-r] * spins[:, r:]).mean(axis=1)
        # Relate the mean spin product to its separation.
        print(f"distance = {r}   <Z_i Z_(i+r)> = {correlation:.5f}")


if __name__ == "__main__":
    main()
