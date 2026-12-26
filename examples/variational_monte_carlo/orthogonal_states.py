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


"""Train two low-energy states with an overlap penalty.

Minimise the total energy of a pair of neural states while discouraging
mutual overlap. The penalty favours a low-energy subspace. Its learned
basis vectors can still mix individual eigenstates.
"""

import jax.numpy as jnp
import numpy as np
import optax

import neuralqx as nqx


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

    # Create two independently seeded representations of the same Hilbert space.
    states = []
    # Give each wavefunction its own Markov chains and parameters.
    for seed in (7, 17):
        # Update the one unconstrained flux variable in the loop.
        sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, sweep_size=2)
        # Use complex outputs so the second state can acquire a different sign.
        network = nqx.nn.MLP(
            space.size, hidden_features=(12,), complex_output=True, rngs=seed
        )
        # Keep the two streams of samples independent.
        states.append(
            nqx.vqs.VariationalState(
                sampler,
                network,
                n_samples=512,
                n_discard_per_chain=32,
                sampler_seed=seed + 1,
            )
        )

    # Couple the two energy optimisations through the normalised fidelity.
    driver = nqx.driver.MultiVMCDriver(
        hamiltonian,
        optax.adam(0.015),
        variational_states=states,
        orthogonality_strength=5.0,
        loss_name="Energy",
    )
    # Enumerate the physical configurations to measure the final fidelity exactly.
    basis = jnp.repeat(space.local_space.all_values()[:, None], graph.n_edges, axis=1)
    # Follow the learned subspace through multiple training stages.
    for _ in range(3):
        # Continue with the same two independent optimiser states.
        driver.run(30, show_progress=False)
        # Evaluate both wavefunctions at the same five configurations.
        waves = np.stack([np.exp(state.log_value(basis)) for state in states])
        # Normalise each vector separately before forming an overlap.
        waves /= np.linalg.norm(waves, axis=1, keepdims=True)
        # Measure fidelity without stochastic overlap noise.
        fidelity = abs(np.vdot(waves[0], waves[1])) ** 2
        # Pair this with the sampled energy sum at the new parameters.
        total = sum(state.expect(hamiltonian).mean.real for state in states)
        # Monitor both targets to reveal the tradeoff.
        print(
            f"step = {driver.step_count:3d}   energy sum = {total:.5f}   fidelity = {fidelity:.5f}"
        )


if __name__ == "__main__":
    main()
