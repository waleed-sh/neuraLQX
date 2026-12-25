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


"""Measure the circulation distribution in a saved plaquette state.

Give the path printed by this example or by state_checkpoint.py to analyse
a previous run. With no arguments the script trains a small electric rotor
and writes a new checkpoint. The five physical configurations fit in memory.
"""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import jax.numpy as jnp
import numpy as np
import optax

import jax
import neuralqx as nqx


def train_plaquette():
    """Optimise the competition between electric energy and curvature."""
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
    # Use the first link to read the common flux magnitude.
    model = nqx.lqx.LqxWCL1D(space)
    # Choose the charge operator in the first link's orientation.
    charge = model.number(0)
    # Add an electric cost to favour small circulations.
    energy = model.curvature_constraint + 0.8 * (charge @ charge)
    # Train the wavefunction with Adam.
    driver = nqx.driver.VMC(energy, optax.adam(0.02), variational_state=state)
    # Take a short series of updates before the measurement.
    driver.run(40, show_progress=False)
    # Protect earlier runs by giving the new file a unique parent.
    directory = Path(mkdtemp(prefix="rotor_", dir="."))
    # Store the coupling alongside the parameters and chains.
    return state.save(directory / "rotor.nqx", metadata={"electric_coupling": 0.8})


def main():
    # Accept the checkpoint of a single U(1) plaquette with one free flux.
    parser = argparse.ArgumentParser(description=__doc__)
    # Leave the path optional so the first run also prepares a state.
    parser.add_argument(
        "checkpoint", nargs="?", type=Path, help="Path to a saved plaquette state"
    )
    # Read the filename supplied on the command line.
    path = parser.parse_args().checkpoint
    # Build the demonstration state only when no path was supplied.
    if path is None:
        # Save the trained wavefunction in a new directory.
        path = train_plaquette()
        # Print the full path for use in a later process.
        print(f"Saved plaquette in {path.resolve()}")

    # Rebuild the model and physical space directly from the saved description.
    restored = nqx.vqs.VariationalState.from_file(path)
    # Read the charge cutoff and the independent link from the saved space.
    space = restored.hilbert
    # Enumerate all possible values of its single independent flux.
    labels = jnp.asarray(space.local_space.all_values(), dtype=space.dtype)
    # Seed the free link in one configuration per circulation.
    seeds = (
        jnp.zeros((len(labels), space.size), dtype=space.dtype)
        .at[:, space.topology.free[0]]
        .set(labels)
    )
    # Reconstruct the other links by enforcing the cyclic Gauss relations.
    basis = np.asarray(space.reimpose_gauge_fixing(seeds))
    # Normalise the log Born weights over the physical configurations.
    weights = jax.nn.softmax(2 * restored.log_value(basis).real)
    # Sort the configurations by their first link, which labels the circulation.
    for index in np.argsort(basis[:, 0]):
        # Quote a probability for each allowed circulation.
        print(f"q = {basis[index, 0]:+d}    probability = {weights[index]:.5f}")


if __name__ == "__main__":
    main()
