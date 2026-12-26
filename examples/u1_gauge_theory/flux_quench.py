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


"""Follow a flux loop after a sudden change in magnetic coupling.

Start in the electric vacuum of a cyclic plaquette. At time zero switch
on the loop term and evolve with the exact finite Hamiltonian in units
where hbar is one. The return probability tracks coherent recurrences.
"""

import numpy as np
from scipy.sparse.linalg import expm_multiply

import neuralqx as nqx


def main():
    # Create the smallest square supporting a closed electric string.
    graph = nqx.graph.Grid2D(2, 2)
    # Truncate each link to three cyclic charges.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Use a common model for the electric and magnetic terms.
    model = nqx.lqx.LqxWCL1D(space)
    # Construct one charge operator per edge.
    charges = [model.number(edge) for edge in graph.edges]
    # Assign an electric cost of one half per unit of squared charge.
    electric = 0.5 * nqx.operator.SumOperator(tuple(q @ q for q in charges))
    # Turn on the plaquette translations after the quench.
    hamiltonian = electric + model.curvature_constraint

    # Find the vacuum row in the product basis.
    basis = np.asarray(space.all_states())
    # Prepare a unit amplitude only on the empty plaquette.
    initial = np.all(basis == 0, axis=1).astype(complex)
    # Choose equally spaced observation times.
    times = np.linspace(0, 6, 13)
    # Apply the exponential directly to the initial vector at every time.
    states = expm_multiply(
        -1j * np.asarray(hamiltonian.to_dense()),
        initial,
        start=0,
        stop=times[-1],
        num=len(times),
    )

    # Compute the electric energy of every basis configuration.
    costs = 0.5 * np.sum(basis**2, axis=1)
    # Follow the conversion of magnetic energy into electric flux.
    for time, psi in zip(times, states, strict=True):
        # Project onto the initial vacuum.
        survival = abs(np.vdot(initial, psi)) ** 2
        # Average the diagonal electric cost with the evolved probabilities.
        energy = np.abs(psi) ** 2 @ costs
        # Report both observables at the same time.
        print(
            f"t = {time:3.1f}   P(vacuum) = {survival:.4f}   electric energy = {energy:.4f}"
        )


if __name__ == "__main__":
    main()
