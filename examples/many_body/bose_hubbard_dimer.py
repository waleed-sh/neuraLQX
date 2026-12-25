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


"""Follow number squeezing in a two-site Bose-Hubbard system.

Hold four particles in the dimer. Increasing on-site repulsion suppresses
number fluctuations around the balanced occupation (2, 2).
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place one bosonic mode on each of two adjoining links.
    graph = nqx.graph.Graph(
        [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0))], is_planar=True
    )
    # Allow either mode to hold all four particles.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 5))
    # Bind the occupations on the two ends of a directed hop.
    ni, nj = s.site("i").value, s.site("j").value
    # Include both directions with the bosonic square-root factors.
    kinetic = (
        s.SymbolicOperatorBuilder(space, "tunnel", hermitian=True)
        .for_each_distinct_pair("i", "j")
        .where((ni > 0) & (nj < 4))
        .emit(s.hop("i", "j"), matrix_element=-(ni * (nj + 1)).sqrt())
        .compile(deduplicate_connected_components=False)
    )

    # Select the conserved four-particle sector in occupation order.
    left = np.arange(5)
    # Convert the two occupations into product-basis indices.
    ids = space.states_to_numbers(np.column_stack([left, 4 - left]))
    # Extract the hopping matrix for this sector.
    tunnel = np.asarray(kinetic.to_dense())[np.ix_(ids, ids)]
    # Count on-site particle pairs in each configuration.
    pairs = (left * (left - 1) + (4 - left) * (3 - left)) / 2

    # Sweep the repulsion relative to unit hopping.
    for repulsion in (0, 1, 4, 16, 64):
        # Find the ground state at fixed particle number.
        _, waves = np.linalg.eigh(tunnel + np.diag(repulsion * pairs))
        # Symmetry fixes the mean occupation of the left well to two.
        variance = np.abs(waves[:, 0]) ** 2 @ (left - 2) ** 2
        # Compare number squeezing and the probability of equal populations.
        print(
            f"U = {repulsion:2d}   variance = {variance:.4f}   P(2,2) = {abs(waves[2, 0]) ** 2:.4f}"
        )


if __name__ == "__main__":
    main()
