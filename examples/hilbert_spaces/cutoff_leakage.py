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


"""Measure the probability lost by projecting a flux shift back to a small basis.

A shift in a larger Hilbert space can carry amplitude across the smaller
cutoff. Compare a broad wave packet with one concentrated near zero.
The larger cyclic boundary lies beyond every occupied input label.
"""

import numpy as np

import neuralqx as nqx
from neuralqx.operator.prebuilt.wcl import U1HolonomyOperator


def main():
    # Isolate one link so the cutoff is the only source of probability loss.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Keep charges from -2 through 2 in the wavefunction.
    small = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Include one more charge at either end for the shifted configurations.
    large = nqx.hilbert.U1Hilbert(graph, cutoff=3)

    # Identify equal charge labels across the two bases.
    embedding = nqx.hilbert.BasisEmbedding(small, large)
    # Construct the unitary shift in the larger space.
    shift = U1HolonomyOperator(large, edge=0)
    # Restrict its input and output to the five retained charge labels.
    projected = np.asarray(nqx.operator.embed_operator(shift, embedding).to_dense())

    # Read the charge corresponding to each entry of the small wavefunction.
    charges = np.asarray(small.all_states())[:, 0]
    # Increase the width of the Gaussian amplitude in the charge basis.
    for width in (0.5, 1.0, 2.0, 4.0):
        # Prepare the unnormalised Gaussian packet.
        amplitude = np.exp(-0.5 * (charges / width) ** 2)
        # Shift a unit vector and keep only its in-basis component.
        retained = projected @ (amplitude / np.linalg.norm(amplitude))
        # Subtract its squared norm from the full unitary probability.
        loss = 1.0 - np.vdot(retained, retained).real
        # Express the missing probability as a percentage.
        print(f"width = {width:.1f}   probability outside cutoff = {loss:.5%}")


if __name__ == "__main__":
    main()
