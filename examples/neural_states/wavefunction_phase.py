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


"""Measure the effect of a learned phase on a loop expectation.

Compare an initial complex MLP with a state of identical magnitudes and
zero phases. Their diagonal charge probabilities agree, while translating
a complete loop probes the phase differences between configurations.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use a small charge basis for the exact expectation.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Produce separate log-magnitude and phase outputs.
    network = nqx.nn.MLP(
        space.size, hidden_features=(12, 12), complex_output=True, rngs=8
    )
    # Obtain the normalised complex wavefunction in product order.
    state = nqx.vqs.VariationalState(hilbert=space, model=network, seed=10)
    # Preserve all 81 coefficients for this comparison.
    psi = np.asarray(state.to_array(max_states=81))
    # Construct the one-component geometry and its elementary translation.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the oriented loop to change all four links together.
    translation = np.asarray(
        model.minimal_loop_holonomy(graph.dressed_minimal_loops()[0]).to_dense()
    )

    # Keep the same probabilities while changing the phase convention locally.
    for label, vector in [("complex", psi), ("magnitude only", np.abs(psi))]:
        # The expectation contains interference between neighbouring networks.
        overlap = np.vdot(vector, translation @ vector)
        # Report both quadratures of the loop expectation.
        print(f"{label:14}   <R> = {overlap.real:+.6f} {overlap.imag:+.6f}i")


if __name__ == "__main__":
    main()
