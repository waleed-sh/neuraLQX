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


"""Optimise a state that is odd under reversal of the electric field.

Project the amplitudes coherently before sampling. The odd state
has a node at zero flux. Global replacements of the free charge let
the chains visit both sides of that node.
"""

import jax.numpy as jnp
import numpy as np
import optax

import jax
import neuralqx as nqx
from neuralqx.nn.projectors import RowProjector
from neuralqx.nn.projectors import field


class ChargeParity(RowProjector, register=False):
    """Project onto eigenvalue sign under simultaneous charge reversal."""

    # Choose the character of the two-element reflection group.
    sign: int = field(static=True, default=1)

    def connections(self, states):
        # Evaluate the wavefunction at a point and its image.
        pair = jnp.stack([states, -states], axis=-2)
        # Broadcast the two coherent weights over all batch axes.
        coefficients = jnp.broadcast_to(
            jnp.array([0.5, 0.5 * self.sign]), pair.shape[:-1]
        )
        # Return the two columns of the projector row.
        return pair, coefficients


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
    # Start from a complex network with no imposed charge symmetry.
    base = nqx.nn.MLP(
        space.size,
        hidden_features=(8, 8),
        activation="tanh",
        complex_output=True,
        rngs=5,
    )
    # Form the antisymmetric part of the wavefunction.
    network = ChargeParity(sign=-1)(base)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Descend within the odd subspace throughout the run.
    driver = nqx.driver.VMC(hamiltonian, optax.adam(0.01), variational_state=state)
    # Use a small training run for the five-charge problem.
    driver.run(50, show_progress=False)

    # Draw a larger batch at the updated parameters.
    state.n_samples = 4096
    # Estimate the energy and its sampling uncertainty.
    result = state.expect(hamiltonian)
    # Quote the statistical error of this finite run.
    print(f"Energy = {result.mean.real:.6f} ± {result.error_of_mean:.6f}")
    # Resolve the final weights including the symmetry-enforced node.
    fluxes = space.local_space.all_values()
    # Construct all five gauge invariant configurations explicitly.
    basis = jnp.repeat(fluxes[:, None], graph.n_edges, axis=1)
    # Normalise the projected model on the physical basis.
    weights = jax.nn.softmax(2 * state.log_value(basis).real)
    # The signs on opposite circulations cancel at the central point.
    print("Probabilities from -2 through 2", np.asarray(weights).round(5))


if __name__ == "__main__":
    main()
