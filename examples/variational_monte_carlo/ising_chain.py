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


"""Optimise a transverse-field Ising chain with stochastic reconfiguration.

Use a short open chain so the final energy can also be measured by a
complete basis sum. The two measurements separate sampling uncertainty
from variational error at the final parameters.
"""

import numpy as np
import optax

import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Couple nearest neighbours ferromagnetically along the open chain.
    bonds = [(i, i + 1) for i in range(space.size - 1)]
    # Use unit coupling and a unit transverse field.
    hamiltonian = (
        s.SymbolicOperatorBuilder(space, "ising", hermitian=True)
        .for_each(("i", "j"), over=bonds)
        .emit(matrix_element=-s.site("i").value * s.site("j").value)
        .for_each_site("i")
        .emit(s.affine("i", scale=-1, bias=0), matrix_element=-1)
        .compile(deduplicate_connected_components=False)
    )

    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Regularise the sampled quantum geometric tensor.
    sr = nqx.optimizer.SR(diag_shift=0.05)
    # Apply the natural-gradient direction with a fixed step length.
    driver = nqx.driver.VMC(
        hamiltonian, optax.sgd(0.03), variational_state=state, preconditioner=sr
    )
    # Optimise the six-spin state.
    driver.run(60, show_progress=False)

    # Draw a larger batch at the updated parameters.
    state.n_samples = 4096
    # Estimate the energy and its sampling uncertainty.
    result = state.expect(hamiltonian)
    # Quote the statistical error of this finite run.
    print(f"Energy = {result.mean.real:.6f} ± {result.error_of_mean:.6f}")
    # Materialise the Hamiltonian only for this small final comparison.
    matrix = np.asarray(hamiltonian.to_dense())
    # Resolve the optimised state in all 64 configurations.
    wave = np.asarray(state.to_array(max_states=64))
    # Compute the variational energy without sampling.
    energy = np.vdot(wave, matrix @ wave).real
    # Find the exact ground energy of the same finite chain.
    ground = np.linalg.eigvalsh(matrix)[0]
    # Report the remaining variational error in units of the coupling.
    print(
        f"Full-basis energy = {energy:.6f}   ground energy = {ground:.6f}   difference = {energy - ground:.6f}"
    )


if __name__ == "__main__":
    main()
