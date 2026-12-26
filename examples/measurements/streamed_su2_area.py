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


"""Accumulate an SU(2) area estimate without storing entire trajectories.

Continue the same chains across batches. Online moments retain the
information needed for a running estimate and its chain-based error.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_gaussian(alpha, states):
    """Penalise large doubled spins and large recoupling labels."""
    # The Born density has exponent -alpha times the sum of squared labels.
    return -0.5 * alpha * jnp.sum(states**2, axis=-1)


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Couple spins zero and one half to a singlet at every vertex.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1)
    # Measure the area of a two-link surface in unit flux scale.
    area = nqx.lqx.LqxSU2(space).get_area(graph.edges[:2])
    # Mix loop, intertwiner and global moves at the spin-one-half cutoff.
    sampler = nqx.sampler.MetropolisSU2(
        space, n_chains=8, weights=(0.6, 0.0, 0.3, 0.1), sweep_size=4
    )
    # Equilibrate a trial state biased towards small spins.
    _, chain = sampler.sample(log_gaussian, 0.12, key=71, chain_length=64)
    # Initialise the online estimator with the first arriving batch.
    moments = None
    # Collect four successive blocks of the trajectories.
    for _ in range(4):
        # Preserve the last Markov configuration and random key across blocks.
        samples, chain = sampler.sample(
            log_gaussian, 0.12, state=chain, chain_length=128
        )
        # Evaluate the diagonal area for each spin network.
        _, values = area.get_conn_padded(samples)
        # Fold this block into the per-chain means and variances.
        moments = nqx.vqs.online_statistics(values.sum(axis=-1), accumulator=moments)
        # Extract the cumulative sampling uncertainty.
        result = moments.to_stats()
        # Report the running estimate in dimensionless units.
        print(
            f"draws = {result.n_samples:4d}   area = {result.mean:.5f} ± {result.error_of_mean:.5f}"
        )


if __name__ == "__main__":
    main()
