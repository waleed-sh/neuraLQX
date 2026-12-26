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


"""Locate the end modes of a finite Su-Schrieffer-Heeger chain.

Import a SciPy hopping matrix in the basis of a single particle. The
first and last bonds are weak. The two states nearest zero have most
of their probability at the boundaries.
"""

import numpy as np
from scipy.sparse import diags

import neuralqx as nqx


def main():
    # Represent the position of one particle by a single discrete label.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Use an ordered basis of twenty positions on the physical chain.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 20))
    # Alternate weak and strong bonds, beginning with a weak bond.
    tunnelling = np.where(np.arange(space.dimension - 1) % 2 == 0, 0.45, 1.0)
    # Fill both off-diagonals of the open-chain hopping matrix.
    matrix = diags([tunnelling, tunnelling], [-1, 1], format="csr")
    # Convert the sparse matrix using the Hilbert space numbering.
    operator = nqx.operator.SparseMatrixOperator.from_scipy(space, matrix)

    # Resolve the full spectrum of the short chain.
    energies, waves = np.linalg.eigh(operator.to_dense())
    # Compare both in-gap states with the nearest pair of bulk states.
    for i in np.argsort(abs(energies))[:4]:
        # Read the probability stored at the two terminal sites.
        ends = np.sum(np.abs(waves[[0, -1], i]) ** 2)
        # Compare localisation with the energy measured from midgap.
        print(f"energy = {energies[i]:+.6f}   end probability = {ends:.4f}")


if __name__ == "__main__":
    main()
