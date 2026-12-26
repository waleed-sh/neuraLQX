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


"""Calculate the half-chain entropy of an antiferromagnetic spin singlet.

For two spin-one-half sites, S_i · S_j = P_ij/2 - I/4 with P the swap.
This form turns the symbolic exchange into a Heisenberg Hamiltonian.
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
    # Use each nearest-neighbour pair once for the open chain.
    bonds = [(i, i + 1) for i in range(space.size - 1)]
    # Implement the exchange and its constant offset on every bond.
    hamiltonian = (
        s.SymbolicOperatorBuilder(space, "heisenberg", hermitian=True)
        .for_each(("i", "j"), over=bonds)
        .emit(s.swap("i", "j"), matrix_element=0.5)
        .emit(matrix_element=-0.25)
        .compile(deduplicate_connected_components=False)
    )

    # Obtain the finite-chain singlet in the product basis.
    _, vectors = np.linalg.eigh(hamiltonian.to_dense())
    # Cut the six spins into two blocks of three.
    wave = vectors[:, 0].reshape(8, 8)
    # Compute squared Schmidt coefficients without building a density matrix.
    probabilities = np.linalg.svd(wave, compute_uv=False) ** 2
    # Remove exact zero weights from the logarithm.
    occupied = probabilities[probabilities > 0]
    # Use base two so a maximally entangled pair contributes one bit.
    entropy = -occupied @ np.log2(occupied)
    # Show the leading weights and total entropy.
    print(
        f"Leading Schmidt weights = {probabilities[:4].round(5)}   entropy = {entropy:.5f} bits"
    )


if __name__ == "__main__":
    main()
