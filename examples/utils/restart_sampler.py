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


"""Start fresh Markov chains around an existing wavefunction.

Change the number of chains for a larger measurement. Restarting with a
new seed lets each chain equilibrate independently of the original run.
Compare chain means to see the spread in the new electric estimates.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Represent the log amplitude by a real two-layer network.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="tanh",
        complex_output=False,
        rngs=7,
    )
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Produce a pilot estimate on the original sixteen chains.
    pilot = np.mean(np.asarray(state.samples[..., 0]) ** 2)
    # Save the pilot run for a change of sampler layout.
    with TemporaryDirectory() as directory:
        # Keep the network and its original sampler description together.
        path = state.save(Path(directory) / "pilot.nqx")
        # Double the number of chains used for production measurements.
        sampler = nqx.sampler.MetropolisU1Gauge(
            space, n_chains=32, n_edges=1, sweep_size=2
        )
        # Construct a compatible target using the new sampler.
        production = nqx.vqs.VariationalState(
            sampler, network, n_samples=512, sampler_seed=17
        )
        # Load the parameters and initialise new chains from a separate seed.
        production.load(path, sampler_mode="restart", sampler_seed=29)

    # Choose the new measurement budget after loading the saved settings.
    production.n_samples = 8192
    # Discard the first sweeps to let the new chains equilibrate.
    production.n_discard_per_chain = 64
    # Average the squared flux separately over time in each chain.
    per_chain = np.mean(np.asarray(production.samples[..., 0]) ** 2, axis=1)
    # Report the pilot and production estimates for the same wavefunction.
    print(f"Pilot <q²> = {pilot:.4f}    production <q²> = {per_chain.mean():.4f}")
    # Describe variation across chains separately from the pooled mean.
    print(
        f"Standard deviation of {len(per_chain)} chain means = {per_chain.std(ddof=1):.4f}"
    )


if __name__ == "__main__":
    main()
