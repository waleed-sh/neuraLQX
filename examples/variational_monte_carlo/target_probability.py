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


"""Tune a charge probability with a nonlinear expectation penalty.

The loss is the squared difference between a measured probability
and its target. Taking the square after averaging lets the state
represent a superposition with any intermediate probability.
"""

import jax.numpy as jnp
import optax

import neuralqx as nqx
from neuralqx.operator.prebuilt import ChargeColoringOperator
from neuralqx.utils.struct import field


class TargetProbability(nqx.operator.PenaltyCost):
    """Penalise deviations from a prescribed projector expectation."""

    # Make the target a fixed part of the objective.
    target: float = field(static=True, default=0.5)

    def expectation_value(self, parent_expectation):
        # Square the error in the ensemble probability.
        return self.factor * (jnp.real(parent_expectation) - self.target) ** 2

    def expectation_gradient(self, parent_expectation):
        # Supply the scalar derivative multiplying the projector gradient.
        return 2 * self.factor * (jnp.real(parent_expectation) - self.target)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Project onto configurations with vanishing flux on the first link.
    neutral = ChargeColoringOperator(space, site=0, charge=0)
    # Ask for half the probability on the neutral circulation.
    objective = TargetProbability(neutral, factor=2.0, target=0.5)
    # Learn an even dependence on the circulating flux with a quadratic model.
    network = nqx.nn.Jastrow(space.size, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 64 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=1024, n_discard_per_chain=24, sampler_seed=11
    )
    # Differentiate through the expectation using the penalty's chain rule.
    driver = nqx.driver.VMC(
        objective,
        optax.adam(optax.cosine_decay_schedule(0.01, 120)),
        variational_state=state,
        loss_name="Penalty",
    )
    # Measure the initial neutral fraction before any updates.
    initial = state.expect(neutral)
    # Train using the squared deviation of the estimated probability.
    driver.run(120, show_progress=False)
    # Measure the trained probability with a larger batch.
    state.n_samples = 8192
    # Evaluate the parent observable directly.
    final = state.expect(neutral)
    # Compare the two measured probabilities with the target.
    print(
        f"Initial = {initial.mean.real:.4f}   target = {objective.target:.4f}   final = {final.mean.real:.4f} ± {final.error_of_mean:.4f}"
    )


if __name__ == "__main__":
    main()
