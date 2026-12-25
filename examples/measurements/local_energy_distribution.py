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


"""Locate large local energies in a trial state.

Bin the local energy by the magnitude of the circulating flux. Each
conditional mean contributes to the total energy in proportion to the
frequency of its bin.
"""

import jax.numpy as jnp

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
    # Choose a Gaussian trial state with visible weight in all three bins.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(0.12)},
        n_samples=8192,
        n_discard_per_chain=32,
        sampler_seed=14,
    )
    # Calculate the local Hamiltonian ratio for each sample.
    local = state.local_estimators(hamiltonian).data.real
    # Identify the absolute circulation of that same sample.
    magnitude = jnp.abs(state.samples[..., 0])

    # Group the two circulation senses together.
    for q in range(3):
        # Select the entries with this absolute charge.
        mask = magnitude == q
        # Compute both the conditional mean and the population of the bin.
        print(
            f"|q| = {q}   weight = {mask.mean():.4f}   local energy = {local[mask].mean():.5f}"
        )
    # Pool all configurations to recover the sample mean.
    print(f"Total mean energy = {local.mean():.5f}")


if __name__ == "__main__":
    main()
