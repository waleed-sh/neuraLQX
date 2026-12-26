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


"""Write a variational Monte Carlo loop with a single trainable stiffness.

A Gaussian wavefunction balances electric fluctuations against a loop
translation. Update its width directly with Optax and follow the energy
and its derivative on each block of samples.
"""

import jax.numpy as jnp
import optax

import neuralqx as nqx


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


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
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Start with a broad Gaussian on the five allowed circulations.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(0.05)},
        n_samples=1024,
        n_discard_per_chain=16,
        sampler_seed=11,
    )
    # Use an adaptive first-order update on this single parameter.
    optimizer = optax.adam(0.02)
    # Carry the moving averages between batches.
    moments = optimizer.init(state.parameters)

    # Recompute the Monte Carlo gradient at every parameter value.
    for step in range(41):
        # Evaluate both quantities on a common batch.
        stats, gradient = state.expect_and_grad(hamiltonian)
        # Record the pre-update parameters and their matching energy.
        if step % 10 == 0:
            # Keep the sign of the derivative visible near the minimum.
            print(
                f"step = {step:2d}   alpha = {state.parameters['alpha']:.4f}   energy = {stats.mean.real:.5f}   slope = {gradient['alpha']:+.5f}"
            )
        # Transform the gradient into an update using the current moments.
        updates, moments = optimizer.update(gradient, moments, state.parameters)
        # Replacing the parameters invalidates the old sample batch.
        state.parameters = optax.apply_updates(state.parameters, updates)


if __name__ == "__main__":
    main()
