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


"""Resume a manual optimisation loop with its Adam moments and step count.

The variational state stores the wavefunction and the sampler. A companion
pytree keeps the update count, first and second moments, and schedule state.
Both files refer to the same point between two updates. Use --save-only
and then --resume DIRECTORY to run the two stages in separate processes.
"""

import argparse
from pathlib import Path
from tempfile import mkdtemp

import jax.numpy as jnp
import optax

import neuralqx as nqx
from neuralqx.utils.io.serialization import load_pytree
from neuralqx.utils.io.serialization import save_pytree


def rotor_energy(space):
    """Balance plaquette translations against an electric cost."""
    # Define the loop and the charge operators on this state's Hilbert space.
    model = nqx.lqx.LqxWCL1D(space)
    # Read the flux through a single link.
    charge = model.number(0)
    # Assign the common circulation a quadratic energy.
    return model.curvature_constraint + 0.8 * (charge @ charge)


def advance(state, optimizer, moments, start, stop):
    """Apply updates in the half-open interval [start, stop)."""
    # Rebuild the objective on the supplied Hilbert space.
    energy = rotor_energy(state.hilbert)
    # Count completed updates across the two stages.
    for step in range(start, stop):
        # Estimate the energy and derivative on the same samples.
        stats, gradient = state.expect_and_grad(energy)
        # Log the first measurement of each stage and every tenth step.
        if step == start or step % 10 == 0:
            # Label this measurement by the number of preceding updates.
            print(f"After {step:2d} updates    energy = {stats.mean.real:.6f}")
        # Advance Adam's moments and its learning-rate schedule together.
        updates, moments = optimizer.update(gradient, moments, state.parameters)
        # Install the new parameters and invalidate the sampled batch.
        state.parameters = optax.apply_updates(state.parameters, updates)
    # Hand the current optimiser state back to the caller.
    return moments


def initial_state():
    """Prepare a gauge invariant wavefunction for the first stage."""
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
    return nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )


def save_run(optimizer):
    """Save both parts of the calculation after fifteen updates."""
    # Create a reproducible state for the first stage.
    state = initial_state()
    # Initialise the moment arrays for this parameter tree.
    moments = optimizer.init(state.parameters)
    # Choose the point at which to pause the optimisation.
    step = 15
    # Carry the optimiser state through the first stage.
    moments = advance(state, optimizer, moments, 0, step)

    # Keep both files together in a fresh directory for this run.
    directory = Path(mkdtemp(prefix="adam_", dir=".")).resolve()
    # Save the wavefunction, chain endpoints and sampler keys.
    state.save(directory / "wavefunction.nqx", metadata={"updates": step})
    # Store the moments, schedule counter and next step index alongside them.
    save_pytree(directory / "adam.nqx", {"moments": moments, "step": jnp.array(step)})
    # Return the directory that can be reused in another process.
    return directory


def main():
    # Support either a complete example or two separate invocations.
    parser = argparse.ArgumentParser(description=__doc__)
    # Choose one stage when running in separate processes.
    stage = parser.add_mutually_exclusive_group()
    # Stop at the checkpoint instead of immediately reopening it.
    stage.add_argument(
        "--save-only", action="store_true", help="Stop after writing both files"
    )
    # Start directly from a previously saved pair.
    stage.add_argument(
        "--resume",
        type=Path,
        metavar="DIRECTORY",
        help="Directory printed by the first stage",
    )
    # Read the selected mode.
    args = parser.parse_args()
    # Use the same learning-rate schedule for both stages.
    optimizer = optax.adam(optax.cosine_decay_schedule(0.025, 40))
    # Select the directory supplied by a previous invocation, if any.
    directory = args.resume
    # By default, create a checkpoint before demonstrating the restart.
    if directory is None:
        # Advance to the interruption point and save both states.
        directory = save_run(optimizer)
        # Print the full path so the next process can find it.
        print(f"Saved training state in {directory}")
        # Leave the remaining updates for the next invocation if requested.
        if args.save_only:
            # Both checkpoint files are complete at this point.
            return

    # Restore the parameters, sample settings and random streams.
    resumed = nqx.vqs.VariationalState.from_file(directory / "wavefunction.nqx")
    # Derive the target layout using the same optimiser transformation.
    template = {"moments": optimizer.init(resumed.parameters), "step": jnp.array(0)}
    # Recover the moment arrays and counters in that layout.
    saved = load_pytree(directory / "adam.nqx", template)
    # Let Adam continue the schedule from the saved counter.
    advance(resumed, optimizer, saved["moments"], int(saved["step"]), 40)
    # Draw a larger batch for a final measurement at the new parameters.
    resumed.n_samples = 4096
    # Evaluate the same objective used during optimisation.
    result = resumed.expect(rotor_energy(resumed.hilbert))
    # Report the post-update energy with its Monte Carlo uncertainty.
    print(f"Final energy = {result.mean.real:.5f} ± {result.error_of_mean:.5f}")


if __name__ == "__main__":
    main()
