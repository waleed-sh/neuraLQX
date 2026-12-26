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


"""Plot the approach to a variational energy minimum.

Keep a numerical log and plot the energy with its Monte Carlo error
at each recorded step. Both outputs describe the pre-update samples
used by the driver.
"""

import matplotlib.pyplot as plt
import optax

import neuralqx as nqx
from neuralqx.utils.io.logging import RuntimeLogger


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Work with one U(1) charge per link.
    model = nqx.lqx.LqxWCL1D(space)
    # Build the unit electric energy on each link.
    charges = [model.number(edge) for edge in graph.edges]
    # Combine the squared fluxes into a single observable.
    electric = nqx.operator.SumOperator(tuple(q @ q for q in charges))
    # Balance the electric cost against cyclic plaquette translation.
    hamiltonian = 0.2 * electric + model.curvature_constraint
    # Use smooth hidden activations to represent a peak near zero flux.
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
    # Collect the physical energy and the electric contribution every two steps.
    logger = RuntimeLogger(every=2)
    # Train with a scheduled rate that decreases towards the end.
    optimizer = optax.adam(optax.cosine_decay_schedule(0.02, 80))
    # Give the energy a stable name in both output files.
    driver = nqx.driver.VMC(
        hamiltonian, optimizer, variational_state=state, loss_name="Energy"
    )
    # Store only the logger's selected records.
    driver.run(
        80,
        obs={"Electric": 0.2 * electric},
        logger=logger,
        store_history=False,
        show_progress=False,
    )

    # Export all recorded series for subsequent analysis.
    logger.save_json("energy_history.json")
    # Read the sampled means with their original step labels.
    steps, means = logger["Energy"]["Mean"].as_arrays()
    # Use the standard error of each mean for the shaded interval.
    _, errors = logger["Energy"]["Sigma"].as_arrays()
    # Read the electric part of the same Hamiltonian.
    _, costs = logger["Electric"]["Mean"].as_arrays()

    # Draw the two contributions on one common energy scale.
    figure, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    # Show the total energy as the main curve.
    ax.plot(steps, means.real, color="#006d77", label="Total energy")
    # Shade one standard error above and below each mean.
    ax.fill_between(
        steps, means.real - errors, means.real + errors, color="#83c5be", alpha=0.55
    )
    # Separate the electric contribution from the total.
    ax.plot(steps, costs.real, color="#be6244", linestyle="--", label="Electric energy")
    # Label both axes with the quantities saved in the history.
    ax.set(xlabel="Optimisation step", ylabel="Energy in lattice units")
    # Place the legend away from the initial transient.
    ax.legend(frameon=False)
    # Save a static figure for use outside Python.
    figure.savefig("energy_history.png", dpi=180)
    # Release the plotting canvas after saving.
    plt.close(figure)
    # Give the final recorded measurement alongside the output paths.
    print(
        f"Last recorded energy = {means[-1].real:.5f} ± {errors[-1]:.5f}   saved energy_history.json and energy_history.png"
    )


if __name__ == "__main__":
    main()
