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


"""Diagonalise the Abelian BF curvature in the physical sector.

The finite cyclic plaquette translation mixes all allowed circulations.
Its invariant ground state has equal probability on each charge network.
The other eigenvalues measure the cost of departing from flatness.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Create an open square so there is only one independent loop.
    graph = nqx.graph.Grid2D(2, 2)
    # Use the product basis to give each matrix row an integer index.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Identify the cyclic Gauss sector within that basis.
    physical = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=2, auto_constraint=True
    )
    # Build the curvature operator 2I - R - R† for the single plaquette.
    curvature = nqx.lqx.LqxWCL1D(space).constraint

    # Enumerate the 625 product states in matrix order.
    basis = space.all_states(max_states=625)
    # Select only rows and columns satisfying the cyclic constraint.
    indices = np.flatnonzero(physical.is_valid(basis))
    # Restrict the curvature matrix to the five physical states.
    matrix = np.asarray(curvature.to_dense())[np.ix_(indices, indices)]
    # Solve for the full spectrum and the normalised ground vector.
    eigenvalues, vectors = np.linalg.eigh(matrix)

    # Display the curvature gap above the flat state.
    print(f"First curvature gap = {eigenvalues[1] - eigenvalues[0]:.6f}")
    # Resolve the lowest eigenvector in the original edge labels.
    for network, amplitude in zip(basis[indices], vectors[:, 0], strict=True):
        # A global phase drops out of the probability.
        print(f"flux = {network.tolist()}   probability = {abs(amplitude) ** 2:.4f}")


if __name__ == "__main__":
    main()
