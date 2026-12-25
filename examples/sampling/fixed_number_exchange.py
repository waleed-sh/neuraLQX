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


"""Sample a trapped three-particle gas with exchange moves.

Exchanges conserve the total occupation while letting particles move
towards the centre of the trap. Each link can hold at most one particle.
"""

from itertools import combinations

import jax.numpy as jnp
import numpy as np

import jax
import neuralqx as nqx


def log_wave(potential, states):
    """Give each configuration its square root Boltzmann weight."""
    # Only occupied links contribute to the trapping energy.
    return -0.5 * (states @ potential)


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Fix the particle count before drawing the initial configurations.
    count = nqx.hilbert.LinearConstraint.sum(tuple(range(graph.n_edges)), target=3)
    # Impose hard-core occupations on the entire chain.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.LocalRange(0, 1, 2), constraint=count
    )
    # Permit exchanges between every pair of links.
    sampler = nqx.sampler.MetropolisExchange(
        space, clusters=tuple(combinations(range(space.size), 2)), n_chains=8
    )
    # Place the trap minimum between the two middle links.
    potential = 0.4 * (jnp.arange(space.size) - 2.5) ** 2
    # Start every chain inside the three-particle sector.
    initial = space.random_state(jax.random.key(12), size=sampler.n_chains)
    # Seed the sampler with these configurations and their matching log densities.
    chain = nqx.sampler.MetropolisSamplerState(
        sigma=initial,
        log_prob=sampler.log_probability(log_wave, potential, initial),
        rng=jax.random.key(13),
    )
    # Relax the initial occupations in the external potential.
    _, chain = sampler.sample(log_wave, potential, state=chain, chain_length=64)
    # Gather a profile across independent chains.
    samples, _ = sampler.sample(log_wave, potential, state=chain, chain_length=1024)
    # Average over chains and time while retaining the spatial axis.
    print(
        "Mean occupation from left to right",
        np.asarray(samples).mean(axis=(0, 1)).round(3),
    )


if __name__ == "__main__":
    main()
