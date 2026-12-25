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


"""Measure the memory of an electric flux along a Markov chain.

A sweep separates consecutive retained measurements by a chosen number
of attempts. Compare lag-one correlations and uncertainties at fixed
retained sample count. Longer sweeps require more proposals.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_gaussian(alpha, states):
    """Penalise large electric flux on every link."""
    # The Born density has exponent -alpha times the squared flux.
    return -0.5 * alpha * jnp.sum(states**2, axis=-1)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use a charge interval wide enough to allow many neighbouring steps.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=5)

    # Increase the spacing between measurements.
    for sweep in (1, 4, 16):
        # Move one link by a single level on each attempt.
        sampler = nqx.sampler.MetropolisNeighbor(space, n_chains=16, sweep_size=sweep)
        # Equilibrate in a broad Gaussian state.
        _, chain = sampler.sample(log_gaussian, 0.1, key=13, chain_length=512)
        # Save the first charge along each trajectory.
        samples, _ = sampler.sample(log_gaussian, 0.1, state=chain, chain_length=512)
        # Preserve the time ordering within each chain.
        flux = samples[..., 0].astype(float)
        # Estimate the common mean and its uncertainty from chain means.
        stats = nqx.vqs.statistics(flux)
        # Form fluctuations about the pooled mean.
        centred = flux - stats.mean
        # Pair only successive points from the same chain.
        lag_one = jnp.mean(centred[:, 1:] * centred[:, :-1]) / jnp.mean(centred**2)
        # Compare statistical memory at the three measurement spacings.
        print(
            f"sweep = {sweep:2d}   lag-one correlation = {lag_one:.4f}   error on mean flux = {stats.error_of_mean:.4f}"
        )


if __name__ == "__main__":
    main()
