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


"""Distinguish changes of edge spins from recoupling moves on K5.

A chain can change an intertwiner while keeping every edge spin fixed.
Separate those steps from colour changes and unchanged configurations.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Couple spins zero and one half to a singlet at every vertex.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1)
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Save every proposal to resolve moves that only change vertex channels.
    sampler = nqx.sampler.MetropolisSU2(
        space, n_chains=8, weights=(0.5, 0.0, 0.4, 0.1), sweep_size=1
    )
    # Collect 256 retained steps per chain.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=2048, n_discard_per_chain=128, sampler_seed=19
    )
    # Keep the chain and time axes separate during differencing.
    samples, chain = state.sample()
    # Isolate the doubled spins on the ten graph edges.
    spins = space.edge_spins(samples)
    # Read the five local recoupling labels.
    channels = space.view(samples).vertex_channels
    # Find all moves changing at least one representation.
    recoloured = jnp.any(spins[:, 1:] != spins[:, :-1], axis=-1)
    # Count channel moves at fixed colouring separately.
    recoupled = ~recoloured & jnp.any(channels[:, 1:] != channels[:, :-1], axis=-1)
    # Compare physical motion with the acceptance counter, which includes warmup.
    print(
        f"Acceptance = {chain.acceptance:.3f}   changed spins = {recoloured.mean():.3f}   channels only = {recoupled.mean():.3f}"
    )
    # Include both rejections and accepted stays in the unchanged category.
    print(f"Unchanged retained steps = {jnp.mean(~(recoloured | recoupled)):.3f}")


if __name__ == "__main__":
    main()
