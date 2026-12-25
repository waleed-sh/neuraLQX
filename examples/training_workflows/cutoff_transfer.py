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


"""Continue a variational calculation at a higher charge cutoff.

Changing the allowed charges leaves the input width fixed. Transfer
the learned weights to a new sampler, evaluate their energy in the
larger space and let the ansatz readjust.
"""

import optax

import neuralqx as nqx


def calculation(graph, cutoff, seed):
    """Build the same cyclic Hamiltonian at a specified cutoff."""
    # Rebuild the gauge relations for the new charge period.
    space = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=cutoff, auto_constraint=True
    )
    # Construct electric and magnetic terms in this space.
    model = nqx.lqx.LqxWCL1D(space)
    # All four oriented charges are equal, so one charge measures their common flux.
    flux = model.number(0)
    # Combine the loop defect with the electric cost of the circulation.
    energy = model.curvature_constraint + 0.8 * (flux @ flux)
    # Use the same input scaling and layer widths at both cutoffs.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="silu",
        complex_output=False,
        rngs=seed,
    )
    # Give each space its own gauge sampler.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, sweep_size=2)
    # Keep enough draws to resolve the tails of the larger basis.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=1024, n_discard_per_chain=32, sampler_seed=seed + 1
    )
    # Return the operator together with its compatible state.
    return state, energy


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Train on the three circulating charges at the first cutoff.
    source, small_energy = calculation(graph, cutoff=1, seed=13)
    # Fit the low-cutoff state before expanding the basis.
    first = nqx.driver.VMC(small_energy, optax.adam(0.02), variational_state=source)
    # Keep the small-space optimisation separate from the new driver.
    first.run(40, show_progress=False)

    # Allocate a compatible network on seven possible charges per link.
    destination, energy = calculation(graph, cutoff=3, seed=29)
    # Evaluate the randomly initialised state in the larger space.
    cold = destination.expect(energy)
    # Copy the parameters while retaining the new sampler and Hilbert space.
    destination.transfer_weights(source)
    # Measure before the first large-space optimisation step.
    warm = destination.expect(energy)
    # Use a fresh optimiser for fine tuning.
    second = nqx.driver.VMC(energy, optax.adam(0.006), variational_state=destination)
    # Relax the transferred state at the enlarged cutoff.
    second.run(40, show_progress=False)
    # Compare all three energies in the same seven-charge Hilbert space.
    final = destination.expect(energy)
    # A warm start is useful only if it transfers the relevant correlations.
    print(
        f"Random = {cold.mean.real:.5f}   transferred = {warm.mean.real:.5f}   refined = {final.mean.real:.5f}"
    )


if __name__ == "__main__":
    main()
