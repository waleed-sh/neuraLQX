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


"""Save a sequence of wavefunctions during training.

Write a snapshot every ten accepted updates. Reopen each state to see
how the electric flux distribution changes as the energy decreases.
Each measurement uses the parameters after the update on the filename.
"""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np
import optax

import neuralqx as nqx


class SaveEvery(nqx.callbacks.Callback):
    """Write snapshots at regular intervals after accepted updates."""

    def __init__(self, directory, interval):
        # Keep all files from this calculation together.
        self.directory = directory
        # Count only updates applied to the wavefunction.
        self.interval = interval

    def step_finished(self, context):
        """Use the post-update state at the end of the step."""
        # Read the completed update count from the driver.
        step = context.driver.step_count
        # Skip rejected updates and intermediate steps.
        if context.accepted and step % self.interval == 0:
            # Pad the number so sorting by name preserves time order.
            path = self.directory / f"step_{step:04d}.nqx"
            # Store a copy of the state with its update count.
            context.state.save(path, metadata={"updates": step})


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Represent the log amplitude by a real two-layer network.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="silu",
        complex_output=False,
        rngs=7,
    )
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Construct the one-component plaquette model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the common circulation magnitude for the electric term.
    charge = model.number(0)
    # Fit the low-energy rotor wavefunction.
    energy = model.curvature_constraint + 0.8 * (charge @ charge)
    # Give each simulation its own persistent checkpoint directory.
    directory = Path(mkdtemp(prefix="snapshots_", dir="."))
    # Set the interval in accepted updates.
    snapshots = SaveEvery(directory, interval=10)
    # Run a single-state optimisation with periodic snapshots.
    driver = nqx.driver.VMC(energy, optax.adam(0.02), variational_state=state)
    # Finish on a multiple of the checkpoint interval.
    driver.run(40, callbacks=snapshots, show_progress=False)

    # Locate this run for subsequent analysis.
    print(f"Snapshots in {directory.resolve()}")
    # Visit the saved parameter sets in chronological order.
    for path in sorted(directory.glob("step_*.nqx")):
        # Continue sampling from the checkpoint for this update.
        restored = nqx.vqs.VariationalState.from_file(path)
        # Increase the measurement budget for each snapshot.
        restored.n_samples = 2048
        # Compute the fraction of configurations with a vanishing circulation.
        fraction = np.mean(np.asarray(restored.samples[..., 0]) == 0)
        # Compare how much weight the wavefunction puts on the vacuum.
        print(f"{path.name}    P(vacuum) = {fraction:.5f}")


if __name__ == "__main__":
    main()
