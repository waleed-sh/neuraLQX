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


"""Optimise an Ising wavefunction with matrix-free natural gradients.

The conjugate-gradient solve uses quantum geometric tensor products.
Its memory requirements do not include a dense parameter-by-parameter
matrix. Keep a positive shift to regularise nearly flat directions.
"""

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

    # Use a hidden layer wide enough to give a redundant parametrisation.
    network = nqx.nn.RBM(space.size, hidden_features=32, complex_output=False, rngs=21)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Apply the metric through directional derivatives inside conjugate gradients.
    sr = nqx.optimizer.SR(
        qgt=nqx.optimizer.qgt_onthefly,
        solver=nqx.optimizer.solver.cg,
        diag_shift=0.08,
        solver_kwargs={"tol": 1e-5, "maxiter": 80},
    )
    # Scale the natural-gradient direction with plain SGD.
    driver = nqx.driver.VMC(
        hamiltonian, optax.sgd(0.025), variational_state=state, preconditioner=sr
    )
    # Track the initial energy on the first batch.
    initial = state.expect(hamiltonian)
    # Continue with the same metric policy for each fresh batch.
    driver.run(30, show_progress=False)
    # Compare energy densities using the same number of spins.
    final = state.expect(hamiltonian)
    # Include the final Monte Carlo uncertainty per spin.
    print(
        f"Initial energy per spin = {initial.mean.real / space.size:.5f}   final = {final.mean.real / space.size:.5f} ± {final.error_of_mean / space.size:.5f}"
    )


if __name__ == "__main__":
    main()
