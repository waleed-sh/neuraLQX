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


"""Decay the learning rate and the SR shift on separate schedules.

Use a short warmup while the sampled metric is heavily regularised.
The shift decreases as optimisation progresses. Both schedules continue
across successive calls to the same driver. A small negative estimate
can occur within sampling error near zero curvature.
"""

import optax

import neuralqx as nqx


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

    # Warm up the learning rate and then reduce it with a cosine profile.
    rate = optax.warmup_cosine_decay_schedule(
        0.002, 0.04, warmup_steps=5, decay_steps=50, end_value=0.002
    )
    # Reduce the diagonal regularisation more slowly at later steps.
    shift = optax.exponential_decay(
        0.1, transition_steps=10, decay_rate=0.5, end_value=0.005
    )
    # Bind the shift schedule to the SR preconditioner.
    sr = nqx.optimizer.SR(diag_shift=shift)
    # Pass the independent step-size schedule to Optax.
    driver = nqx.driver.VMC(
        curvature, optax.sgd(rate), variational_state=state, preconditioner=sr
    )
    # Group the updates into reporting intervals.
    for steps in (5, 10, 10, 10, 15):
        # Keep both the optimiser history and the global step counter.
        driver.run(steps, show_progress=False)
        # Read the index of the last completed update.
        index = driver.step_count - 1
        # Measure flatness after this block.
        value = state.expect(curvature)
        # Associate the residual with the last rate and shift used.
        print(
            f"updates = {driver.step_count:2d}   rate = {rate(index):.4f}   shift = {shift(index):.4f}   curvature = {value.mean.real:.6f} ± {value.error_of_mean:.6f}"
        )


if __name__ == "__main__":
    main()
