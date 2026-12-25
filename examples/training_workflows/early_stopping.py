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


"""Stop a BF calculation after several small residuals.

Require the sampled mean plus two estimated errors to remain below a
chosen threshold for several batches. This practical stopping rule
still calls for a fresh measurement of the final state.
"""

import optax

import neuralqx as nqx


class FlatnessTarget(nqx.callbacks.Callback):
    """Stop once the upper error estimate stays below 0.01."""

    def run_started(self, context):
        # Start a new streak for each run.
        self.streak = 0

    def update_computed(self, context):
        # Inspect the current loss before the proposed parameter change.
        upper = context.loss.mean.real + 2 * context.loss.error_of_mean
        # A noisy excursion resets the count.
        self.streak = self.streak + 1 if upper < 0.01 else 0
        # Ask the driver to stop after three consecutive qualifying batches.
        if self.streak >= 3:
            # Keep the stopping reason with the callback decision.
            return nqx.callbacks.CallbackControl.stop_run(
                "Three small curvature estimates"
            )


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Minimise the curvature at a fixed learning rate.
    driver = nqx.driver.VMC(curvature, optax.adam(0.012), variational_state=state)
    # Use a strict maximum budget even if the criterion is never reached.
    driver.run(120, callbacks=FlatnessTarget(), show_progress=False)
    # Take a fresh measurement with more samples after stopping.
    state.n_samples = 8192
    # Read the final residual independently of the stopping batches.
    final = state.expect(curvature)
    # The accepted update count may be smaller than the iteration budget.
    print(
        f"Updates = {driver.step_count}   final curvature = {final.mean.real:.6f} ± {final.error_of_mean:.6f}"
    )


if __name__ == "__main__":
    main()
