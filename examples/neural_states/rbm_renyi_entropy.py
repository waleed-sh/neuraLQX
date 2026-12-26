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


"""Measure the second Rényi entropy of a complex RBM state.

Moving the cut changes the number of spins in each subsystem. A pure
wavefunction has the same entropy on the two sides of a given cut.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Initialise a complex restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=True, rngs=17)
    # Use the variational state to normalise over this small product basis.
    state = nqx.vqs.VariationalState(hilbert=space, model=network, seed=18)
    # Keep the phases when forming the pure-state coefficient matrix.
    wave = np.asarray(state.to_array(max_states=64))

    # Move the bipartition from the first to the penultimate bond.
    for cut in range(1, space.size):
        # Index the left and right spin strings separately.
        coefficients = wave.reshape(2**cut, -1)
        # Trace the right subsystem out of the pure state.
        reduced = coefficients @ coefficients.conj().T
        # Compute the purity as the squared Frobenius norm.
        purity = np.vdot(reduced, reduced).real
        # Express the second Rényi entropy in bits.
        print(
            f"left spins = {cut}   purity = {purity:.6f}   S2 = {-np.log2(purity):.6f} bits"
        )


if __name__ == "__main__":
    main()
