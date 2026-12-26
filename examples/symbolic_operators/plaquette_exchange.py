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


"""Find the resonating states of a square ring exchange.

A term is active only if the four occupations alternate. Flipping all
four bits then connects the two dimer coverings. Their symmetric and
antisymmetric superpositions split in energy.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Use zero and one as the local occupation numbers.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 2))
    # Assign one symbol to each consecutive side.
    p, q, r, t = [s.site(label).value for label in ("p", "q", "r", "t")]
    # Accept the two alternating bit patterns.
    alternating = ((p > 0) & (q < 1) & (r > 0) & (t < 1)) | (
        (p < 1) & (q > 0) & (r < 1) & (t > 0)
    )
    # A one-step rotation exchanges the two coverings.
    rotation = s.permute("p", "q", "r", "t")
    # Apply the rotation only inside the flippable sector.
    exchange = (
        s.SymbolicOperatorBuilder(space, "ring_exchange", hermitian=True)
        .for_each_plaquette("p", "q", "r", "t", over=[(0, 1, 2, 3)])
        .where(alternating)
        .emit(rotation, matrix_element=-1)
        .compile(deduplicate_connected_components=False)
    )

    # Select the two alternating coverings in the product basis.
    indices = space.states_to_numbers(np.array([[1, 0, 1, 0], [0, 1, 0, 1]]))
    # Resolve the even and odd superpositions by diagonalisation.
    energies, vectors = np.linalg.eigh(
        np.asarray(exchange.to_dense())[np.ix_(indices, indices)]
    )
    # Quote the relative sign, which is independent of eigenvector phase.
    for energy, wave in zip(energies, vectors.T, strict=True):
        # Equal signs identify the bonding state.
        print(f"energy = {energy:+.1f}   relative amplitude = {wave[1] / wave[0]:+.1f}")


if __name__ == "__main__":
    main()
