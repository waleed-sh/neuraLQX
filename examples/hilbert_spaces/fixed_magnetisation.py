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


"""Count states of an Ising ring at fixed magnetisation.

For eight spins, half filling still allows several domain wall counts.
The degeneracy of each count gives the density of states of the classical
ferromagnet in the zero-magnetisation sector.
"""

from collections import Counter

import numpy as np

import neuralqx as nqx


def main():
    # Arrange eight vertices on a ring with one spin per edge.
    vertices = [(i, 0, 0) for i in range(8)]
    # Close the last bond back to the first vertex.
    graph = nqx.graph.Graph(
        [(v, vertices[(i + 1) % len(vertices)]) for i, v in enumerate(vertices)],
        is_planar=True,
    )

    # Use the two eigenvalues of the Pauli Z operator.
    spin = nqx.hilbert.ExplicitLocalSpace((-1, 1))
    # Build the full product basis before selecting a sector.
    space = nqx.hilbert.HomogeneousHilbert(graph, spin)
    # Require equal numbers of up and down spins.
    balance = nqx.hilbert.LinearConstraint.sum(tuple(range(graph.n_edges)), target=0)
    # Attach the constraint to the same edge layout.
    sector = space.with_constraint(balance)

    # Enumerate the small product basis and retain the balanced configurations.
    basis = space.all_states(max_states=256)
    # Work with one row per allowed spin configuration.
    spins = np.asarray(basis[sector.is_valid(basis)])

    # Count sign changes across every bond, including the periodic seam.
    walls = np.count_nonzero(spins != np.roll(spins, 1, axis=1), axis=1)
    # Group configurations of equal energy for a ferromagnetic coupling J = 1.
    for count, degeneracy in sorted(Counter(walls).items()):
        # Each domain wall costs two units relative to an aligned bond.
        print(
            f"walls = {count}   energy = {2 * count - graph.n_edges:3d}   states = {degeneracy}"
        )


if __name__ == "__main__":
    main()
