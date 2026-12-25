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


"""Resolve the low-temperature entropy of a frustrated Ising triangle.

Three antiferromagnetic bonds cannot all be satisfied at once. A uniform
field favours one magnetisation sector and partially lifts the degeneracy.
"""

import numpy as np
from scipy.special import softmax

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place the three spins on the edges of one triangle.
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    # Close the antiferromagnetic cycle.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, a)], is_planar=True)
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Add each antiferromagnetic bond once in units of J = 1.
    exchange = (
        s.SymbolicOperatorBuilder(space, "triangle", hermitian=True)
        .for_each(("i", "j"), over=[(0, 1), (1, 2), (2, 0)])
        .emit(matrix_element=s.site("i").value * s.site("j").value)
        .compile(deduplicate_connected_components=False)
    )
    # Obtain the exchange energy of each classical configuration.
    energies = np.diag(exchange.to_dense())
    # Sum the spin labels to obtain the Zeeman moment.
    moment = np.asarray(space.all_states()).sum(axis=1)

    # Cross the polarisation threshold at a small nonzero temperature.
    for field in (0, 0.5, 1.5, 2.0, 2.5):
        # Include the Zeeman contribution for this field.
        levels = energies - field * moment
        # Normalise the Boltzmann distribution at k_B T = 0.05.
        probabilities = softmax(-levels / 0.05)
        # Measure the thermal entropy in units of Boltzmann's constant.
        entropy = -probabilities @ np.log(probabilities)
        # Compare residual degeneracy with the mean magnetisation per spin.
        print(
            f"h = {field:.1f}   entropy = {entropy:.5f}   magnetisation = {probabilities @ moment / 3:.4f}"
        )


if __name__ == "__main__":
    main()
