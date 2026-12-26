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


"""Resolve the two parts of the QRLG Hamilton constraint near zero.

Exclude zero fluxes to remove the completely degenerate boundary
configurations. For each Barbero-Immirzi parameter, select the eigenstate
of the full constraint whose eigenvalue has the smallest magnitude.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Associate three independent flux directions with one vertex.
    graph = nqx.graph.SingleVertexGraph(3)
    # Start the positive flux lattice at one to exclude vanishing directions.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2, positive_qn=True, qn_start=1)
    # Construct the quantum-reduced model on this finite basis.
    model = nqx.lqx.LqxQR(space)

    # Keep the lapse fixed at one and vary the Barbero-Immirzi parameter.
    for gamma in (0.5, 0.8, 1.0, 1.5):
        # Include the flux factors on both sides of the paired shifts.
        euclidean = np.asarray(model.get_euclidean_constraint(immirzi=gamma).to_dense())
        # Evaluate the negative sum of squared directional differences.
        lorentzian = np.asarray(
            model.get_lorentzian_constraint(immirzi=gamma).to_dense()
        )
        # Find eigenvectors of the complete Hermitian constraint.
        values, vectors = np.linalg.eigh(euclidean + lorentzian)
        # A constraint solution seeks the eigenvalue closest to zero.
        index = np.argmin(np.abs(values))
        # Resolve this state in the original three-flux basis.
        psi = vectors[:, index]
        # Measure each contribution on the same state.
        he = np.vdot(psi, euclidean @ psi).real
        # Retain the sign of the Lorentzian contribution.
        hl = np.vdot(psi, lorentzian @ psi).real
        # Compare the separate expectations with their sum.
        print(
            f"gamma = {gamma:.1f}   <H_E> = {he:+.5f}   <H_L> = {hl:+.5f}   <H> = {values[index]:+.5f}"
        )


if __name__ == "__main__":
    main()
