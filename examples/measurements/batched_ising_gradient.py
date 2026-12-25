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


"""Evaluate a many-spin energy gradient in small batches.

Stream the operator connections and chunk the model evaluation on an
open chain. Identify which pairs of spins have the largest initial
energy derivatives in a real Jastrow ansatz.
"""

import numpy as np

import jax
import neuralqx as nqx
from neuralqx.operator import symbolic as s


def main():
    # Create an open chain with fourteen spin variables.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(14)], is_planar=True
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
    # Assign a trainable pair coupling to every pair of sites.
    network = nqx.nn.Jastrow(space.size, complex_output=False, rngs=8)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Limit model calls and stream the Hamiltonian connections.
    options = nqx.vqs.LocalEstimatorOptions(
        chunk_size=64, operator_streaming=True, operator_streaming_chunk_size=8
    )
    # Evaluate the gradient at the same parameters as the energy.
    stats, gradient = state.expect_and_grad(hamiltonian, options=options)
    # Identify the matrix-shaped parameter block of the Jastrow model.
    coupling = next(
        leaf[..., 0] for leaf in jax.tree.leaves(gradient) if leaf.ndim == 3
    )
    # Retain the upper triangle of the symmetric pair derivatives.
    rows, cols = np.triu_indices(space.size, k=1)
    # Rank bonds by the magnitude of their energy sensitivity.
    rank = np.argsort(-np.abs(np.asarray(coupling)[rows, cols]))
    # Report the current energy and the most influential couplings.
    print(f"Energy per spin = {stats.mean.real / space.size:.5f}")
    # Show the leading three derivatives in site order.
    for i in rank[:3]:
        # A sign indicates which way to vary that matrix entry.
        print(
            f"pair = ({rows[i]}, {cols[i]})   derivative = {coupling[rows[i], cols[i]]:+.5f}"
        )


if __name__ == "__main__":
    main()
