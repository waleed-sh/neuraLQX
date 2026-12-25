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


"""Optimise a flux envelope while holding its phase gradient fixed.

A prescribed phase increment represents a fixed twist. Partition an
Optax update by parameter name so only the width of the Gaussian can
relax in response to that twist.
"""

import jax.numpy as jnp
import optax

import neuralqx as nqx


def log_wave(parameters, states):
    """Attach a phase gradient to a positive Gaussian envelope."""
    # All four oriented charges equal the circulation.
    q = states[..., 0]
    # Exponentiate the width parameter to keep the width positive.
    width = jnp.exp(parameters["log_width"])
    # Separate the trainable magnitude and prescribed phase.
    return -0.5 * (q / width) ** 2 + 1j * parameters["twist"] * q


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
    # Set the initial log stiffness and the fixed phase per unit circulation.
    parameters = {"log_width": jnp.array(0.4), "twist": jnp.array(0.6)}
    # Couple the complex function to the gauge sampler.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_wave,
        parameters=parameters,
        n_samples=1024,
        n_discard_per_chain=24,
        sampler_seed=8,
    )
    # Route changes in the prescribed phase to a zero update.
    optimizer = optax.multi_transform(
        {"fit": optax.adam(0.03), "fixed": optax.set_to_zero()},
        {"log_width": "fit", "twist": "fixed"},
    )
    # Minimise the twisted state energy.
    driver = nqx.driver.VMC(hamiltonian, optimizer, variational_state=state)
    # Observe how the envelope relaxes at fixed phase.
    for _ in range(3):
        # Advance twenty optimisation steps.
        driver.run(20, show_progress=False)
        # Read the physical width from its unconstrained logarithm.
        width = jnp.exp(state.parameters["log_width"])
        # Relate the optimised width to the prescribed twist.
        print(
            f"twist = {state.parameters['twist']:.3f}   width = {width:.4f}   energy = {state.expect(hamiltonian).mean.real:.5f}"
        )


if __name__ == "__main__":
    main()
