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


"""Measure an expensive observable less often than the loss.

Train against the loop defect and sample the electric fluctuations only
every tenth update. A callback records both the value and the step on
the same pre-update state as the gradient.
"""

import optax

import neuralqx as nqx


class ElectricHistory(nqx.callbacks.Callback):
    """Record a sparse history of a second observable."""

    def __init__(self, observable):
        # Retain the operator independently of the driver objective.
        self.observable = observable
        # Store only scalar measurements between calls.
        self.records = []

    def update_computed(self, context):
        # Count the upcoming update from one for the printed history.
        step = context.driver.step_count + 1
        # Evaluate the secondary observable on every tenth batch.
        if step % 10 == 0:
            # Reuse the configurations that produced the current loss.
            value = context.state.expect(self.observable)
            # Copy the measurements before the driver advances.
            self.records.append(
                (step, float(context.loss.mean.real), float(value.mean.real))
            )


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # Choose the squared circulation as a second observable.
    flux = model.number(0)
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Reserve a separate history for the occasional measurements.
    measure = ElectricHistory(flux @ flux)
    # Use the inexpensive flatness loss at every step.
    driver = nqx.driver.VMC(curvature, optax.adam(0.01), variational_state=state)
    # Invoke the measurement callback throughout the run.
    driver.run(50, callbacks=measure, show_progress=False)

    # Pair the stored electric fluctuation with its contemporaneous residual.
    for step, residual, second_moment in measure.records:
        # Each row refers to the same batch of flux networks.
        print(
            f"update = {step:2d}   curvature = {residual:.5f}   <q²> = {second_moment:.5f}"
        )


if __name__ == "__main__":
    main()
