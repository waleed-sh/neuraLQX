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


"""Pool flux measurements from both sides of a sampling checkpoint.

A stored batch supports a second analysis of the same configurations.
Advance the restored chains explicitly before adding any more observations
to the histogram, so the first batch is counted only once.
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
    # Collect the first block of the measurement.
    state.sample()
    # Keep the intermediate file only for this round trip.
    with TemporaryDirectory() as directory:
        # Save the existing draws as well as the chain endpoints.
        path = state.save(Path(directory) / "block.nqx", include_samples=True)
        # Continue with the saved random stream and the original chain count.
        resumed = nqx.vqs.VariationalState.from_file(path, sampler_mode="continue")

    # Read the first block without advancing any chain.
    first = np.asarray(resumed.samples[..., 0])
    # Draw the next block from the stored endpoints.
    samples, _ = resumed.sample()
    # Keep only the first link for the histogram.
    second = np.asarray(samples[..., 0])
    # Extend each chain along its time axis.
    combined = np.concatenate((first, second), axis=1)
    # Report the two contributions to each bin and its combined probability.
    print("flux   first   second   pooled fraction")
    # Visit the five cyclic charge labels.
    for q in range(-2, 3):
        # Compare counts in consecutive blocks without assuming independent draws.
        print(
            f"{q:+4d}   {(first == q).sum():5d}   {(second == q).sum():6d}   {(combined == q).mean():.4f}"
        )


if __name__ == "__main__":
    main()
