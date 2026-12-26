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


"""Sample a discrete Gaussian with the low-level Metropolis interface.

Warm up the chains once and carry their state into the measurement run.
Compare how often small and large fluxes occur on a chosen link.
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
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Select single-site proposals and take four attempts per saved sample.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16, sweep_size=4)
    # Initialise the chains for a Gaussian of fixed stiffness.
    alpha = 0.65
    # Use a separate chain state to retain the random stream and the last points.
    chain = sampler.reset(log_gaussian, alpha, key=19)
    # Equilibrate before accumulating the histogram.
    _, chain = sampler.sample(log_gaussian, alpha, state=chain, chain_length=64)
    # Continue from the endpoints of the warmup.
    samples, chain = sampler.sample(log_gaussian, alpha, state=chain, chain_length=1024)
    # Pool the first link across chains and retained times.
    charges = samples[..., 0].ravel()
    # Enumerate the charge labels in increasing order.
    for q in space.local_space.all_values():
        # Normalise the count by the total number of draws.
        print(f"q = {q:+d}   probability = {jnp.mean(charges == q):.4f}")


if __name__ == "__main__":
    main()
