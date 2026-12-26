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


"""Distribute Markov chains across four logical CPU devices.

Each shard holds complete histories for a subset of the chains.
Compute a charge measurement locally on each shard and then over the
global sample array. Run this script in a fresh Python process.
"""

import os


def main():
    # Choose 4 logical CPU devices before importing the simulation stack.
    os.environ["JAX_PLATFORMS"] = "cpu"
    # These devices share a single host and process.
    os.environ["JAX_NUM_CPU_DEVICES"] = "4"
    # Select the work axes for this example.
    os.environ["NEURALQX_SHARDING"] = "samples"

    # Import the simulation stack only after configuring the process.
    import numpy as np

    import neuralqx as nqx

    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Sample the circulating flux and keep the global array sharded.
    samples = state.samples
    # Inspect each device's contribution to the total estimate.
    for shard in samples.addressable_shards:
        # Copy only this device's link charges to the host.
        local = np.asarray(shard.data[..., 0])
        # Make the independent chain ranges explicit.
        print(
            f"{shard.device}   chains = {shard.index[0]}   local <q²> = {np.mean(local**2):.5f}"
        )

    # Compute the physical expectation over all chains at once.
    flux = nqx.lqx.LqxWCL1D(space).number(0)
    # The standard error uses the global batch.
    stats = state.expect(flux @ flux)
    # Report the actual sample budget across all devices.
    print(
        f"Global <q²> = {stats.mean.real:.5f} ± {stats.error_of_mean:.5f}   draws = {stats.n_samples}"
    )


if __name__ == "__main__":
    main()
