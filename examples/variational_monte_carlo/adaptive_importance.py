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


"""Track importance sampling during variational energy minimisation.

The exponent used to collect a batch can change during the gradient
update. Track the next exponent together with the weight concentration
of the batch used for a fresh energy measurement.
"""

import jax.numpy as jnp
import optax

import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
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
    # Broaden the initial distribution and adapt after every five gradients.
    policy = nqx.sampler.ImportanceSampling(exponent=1.5, adaptive=True, update_every=5)
    # Combine adaptive weights with constraint-preserving moves.
    sampler = nqx.sampler.MetropolisU1Gauge(
        space, n_chains=16, sweep_size=2, importance_sampling=policy
    )
    # Represent the log amplitude by a real two-layer network.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="tanh",
        complex_output=False,
        rngs=7,
    )
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Optimise the physical energy using the automatically reweighted gradient.
    driver = nqx.driver.VMC(hamiltonian, optax.adam(0.015), variational_state=state)

    # Examine the sampling distribution after each block of training.
    for _ in range(5):
        # Continue the same driver so adaptation carries across blocks.
        driver.run(10, show_progress=False)
        # Draw a measurement batch at the updated parameters.
        result = state.expect(hamiltonian)
        # Read its frozen sampling exponent.
        exponent = state.sample_measure.exponent
        # Measure the fraction of samples retained in the weight-only ESS.
        efficiency = 1 / (state.n_samples * jnp.sum(state.sample_weights**2))
        # Report the corrected energy with the proposal statistics.
        print(
            f"step = {driver.step_count:2d}   exponent = {exponent:.3f}   weight ESS fraction = {efficiency:.3f}   energy = {result.mean.real:.5f}"
        )


if __name__ == "__main__":
    main()
