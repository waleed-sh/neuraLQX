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


"""Study revivals of a Néel state in a periodic PXP chain.

A Rydberg excitation can flip only if its two neighbours are unexcited.
The initial alternating pattern belongs to the nearest-neighbour
blockade sector, which is preserved by every allowed move.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Arrange eight link occupations on a closed cycle.
    length = 8
    # Join the last vertex to the first to make a ring.
    graph = nqx.graph.Graph(
        [((i, 0, 0), ((i + 1) % length, 0, 0)) for i in range(length)], is_planar=True
    )
    # Use zero and one as the local occupation numbers.
    space = nqx.hilbert.HomogeneousHilbert(graph, nqx.hilbert.LocalRange(0, 1, 2))
    # Assign a centre site and its two cyclic neighbours to each term.
    triplets = [((i - 1) % length, i, (i + 1) % length) for i in range(length)]
    # Require both flanking occupations to vanish before flipping the centre.
    pxp = (
        s.SymbolicOperatorBuilder(space, "pxp", hermitian=True)
        .for_each(("l", "i", "r"), over=triplets)
        .where((s.site("l").value < 1) & (s.site("r").value < 1))
        .emit(s.affine("i", scale=-1, bias=1), matrix_element=1)
        .compile(deduplicate_connected_components=False)
    )

    # Start in the alternating excitation pattern.
    basis = np.asarray(space.all_states())
    # Locate the corresponding basis vector by its occupations.
    initial = np.all(basis == np.arange(length) % 2, axis=1).astype(float)
    # Resolve the spectral weights of this initial state.
    levels, vectors = np.linalg.eigh(pxp.to_dense())
    # Each energy contributes a phase to the return amplitude.
    weights = np.abs(vectors.conj().T @ initial) ** 2
    # Observe the early decay and subsequent partial return.
    for time in np.arange(0, 10, 0.5):
        # Interfere the phases before squaring the amplitude.
        amplitude = weights @ np.exp(-1j * time * levels)
        # The squared overlap measures the revival.
        print(f"t = {time:3.1f}   return probability = {abs(amplitude) ** 2:.5f}")


if __name__ == "__main__":
    main()
