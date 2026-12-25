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


"""Propagate one hard-core boson from the end of a chain.

The particle-conserving hopping term leaves the one-particle block
closed. Evolve in that block and track the spatial probability profile.
"""

import numpy as np
from scipy.sparse.linalg import expm_multiply

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use zero and one as the local occupation numbers.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 2))
    # List each nearest-neighbour bond once in increasing site order.
    bonds = [(i, i + 1) for i in range(space.size - 1)]
    # Exchanges between unequal occupations move a hard-core boson.
    hopping = (
        s.SymbolicOperatorBuilder(space, "hopping", hermitian=True)
        .for_each(("i", "j"), over=bonds)
        .where((s.site("i").value - s.site("j").value).pow(2) > 0)
        .emit(s.swap("i", "j"), matrix_element=-1)
        .compile(deduplicate_connected_components=False)
    )

    # Order the one-particle states by the position of the occupied link.
    positions = np.eye(space.size, dtype=int)
    # Translate the states into indices of the full product basis.
    ids = space.states_to_numbers(positions)
    # Keep only the one-particle matrix elements.
    matrix = np.asarray(hopping.to_dense())[np.ix_(ids, ids)]
    # Start at the first link and propagate with hbar equal to one.
    waves = expm_multiply(-1j * matrix, positions[0], start=0, stop=5, num=11)

    # Track the probability front along the six links.
    for time, wave in zip(np.linspace(0, 5, 11), waves, strict=True):
        # Each entry refers to one site in spatial order.
        print(f"t = {time:.1f}   occupations = {(np.abs(wave) ** 2).round(3)}")


if __name__ == "__main__":
    main()
