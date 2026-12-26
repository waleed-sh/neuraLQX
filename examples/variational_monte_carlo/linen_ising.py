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


"""Train a custom Flax Linen wavefunction on an open Ising chain.

The ansatz assigns one shared weight to each domain wall. Its single
variational parameter controls the balance between aligned spins and
the delocalising transverse field.
"""

import jax.numpy as jnp
import optax
from flax import linen as nn

import neuralqx as nqx
from neuralqx.operator import symbolic as s


class DomainWallState(nn.Module):
    """Use a trainable log weight for every broken bond."""

    @nn.compact
    def __call__(self, spins):
        # Initialise a scalar in a spin-inversion symmetric state.
        cost = self.param("cost", nn.initializers.zeros, ())
        # Compare adjacent spins along the final axis.
        broken = spins[..., 1:] != spins[..., :-1]
        # Penalise each domain wall by the same amount.
        return -cost * jnp.sum(broken, axis=-1)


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

    # Initialise the Linen parameters using the variational state's seed.
    network = DomainWallState()
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Separate the network and sampler random streams.
    state = nqx.vqs.VariationalState(
        sampler, network, seed=5, sampler_seed=6, n_samples=1024, n_discard_per_chain=24
    )
    # Train the domain wall coefficient with stochastic gradient descent.
    driver = nqx.driver.VMC(hamiltonian, optax.sgd(0.015), variational_state=state)
    # Optimise in the spin-inversion symmetric family.
    driver.run(40, show_progress=False)

    # Draw a larger batch at the updated parameters.
    state.n_samples = 4096
    # Estimate the energy and its sampling uncertainty.
    result = state.expect(hamiltonian)
    # Quote the statistical error of this finite run.
    print(f"Energy = {result.mean.real:.6f} ± {result.error_of_mean:.6f}")
    # Count the average number of domain walls of the learned state.
    samples = state.samples
    # A change of sign marks a broken ferromagnetic bond.
    walls = jnp.sum(samples[..., :-1] != samples[..., 1:], axis=-1)
    # Report the density relative to the five open-chain bonds.
    print(f"Domain wall density = {walls.mean() / (space.size - 1):.5f}")


if __name__ == "__main__":
    main()
