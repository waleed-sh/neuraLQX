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


"""Compare long and short proposals for the same flux distribution.

Measure both acceptance and the mean squared charge displacement per
attempt. A large acceptance fraction alone can hide slow diffusion.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_gaussian(alpha, states):
    """Penalise large electric flux on every link."""
    # The Born density has exponent -alpha times the squared flux.
    return -0.5 * alpha * jnp.sum(states**2, axis=-1)


def main():
    # Study a single bounded link so every attempt selects the same degree of freedom.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Use a wide charge range compared with the width of the Gaussian.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=10)

    # Compare uniform replacements with moves to neighbouring charge values.
    for rule in (nqx.sampler.MetropolisLocal, nqx.sampler.MetropolisNeighbor):
        # Save the state after each proposal, including rejections.
        sampler = rule(space, n_chains=16, sweep_size=1)
        # Discard the first 128 moves of each chain.
        _, chain = sampler.sample(log_gaussian, 0.2, key=9, chain_length=128)
        # Measure motion in the equilibrated region.
        samples, chain = sampler.sample(
            log_gaussian, 0.2, state=chain, chain_length=1024
        )
        # Keep time differences within each chain.
        distance = jnp.mean(jnp.diff(samples[..., 0], axis=1) ** 2)
        # The acceptance counters also include warmup attempts.
        print(
            f"{rule.__name__:20}   acceptance = {chain.acceptance:.3f}   mean squared jump = {distance:.3f}"
        )


if __name__ == "__main__":
    main()
