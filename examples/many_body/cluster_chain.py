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


"""Implement a three-spin cluster Hamiltonian as a JAX row kernel.

Each term flips the middle spin and multiplies by the Z eigenvalues of
its two neighbours. At open boundaries two edge degrees of freedom
remain free. Resolve the ground-state degeneracy and excitation gap.
"""

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx


class ClusterChain(nqx.operator.ComputationalOperator):
    """Generate the open-chain stabiliser connections for one spin string."""

    @property
    def max_conn_size(self):
        # Only interior spins have two neighbours.
        return self.hilbert.size - 2

    @property
    def dtype(self):
        # Use real coefficients for products of Pauli Z and X.
        return jnp.dtype(jnp.float64)

    @property
    def is_hermitian(self):
        # Reversing the central flip leaves both neighbouring signs unchanged.
        return True

    @property
    def adjoint(self):
        # The adjoint therefore has the same row kernel.
        return self

    def _get_conn_padded_kernel(self, state):
        # Make one mask per interior site, omitting the two boundary spins.
        masks = jnp.eye(self.hilbert.size, dtype=bool)[1:-1]
        # Apply Pauli X to a different centre in each connected configuration.
        targets = jnp.where(masks, -state, state)
        # Read both neighbouring Z eigenvalues from the unflipped spin string.
        weights = -(state[:-2] * state[2:]).astype(self.dtype)
        # neuraLQX supplies the batch axes around this single-state kernel.
        return targets, weights


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Construct the negative sum of open-chain Z X Z stabilisers.
    hamiltonian = ClusterChain(space)
    # Count the exact levels on six sites without constructing Pauli products.
    levels = np.linalg.eigvalsh(hamiltonian.to_dense(max_states=64))
    # Group equal eigenvalues at a tolerance appropriate for this small matrix.
    energies, counts = np.unique(levels.round(7), return_counts=True)
    # Compare the edge-state multiplicity with the first bulk excitation.
    print(
        f"Ground energy = {energies[0]:.2f}   degeneracy = {counts[0]}   gap = {energies[1] - energies[0]:.2f}"
    )


if __name__ == "__main__":
    main()
