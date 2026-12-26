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


"""Resolve lattice momentum on a ring of four spins.

Translate a complex wavefunction by all four lattice offsets. Fourier
phases isolate the four translation sectors, whose norms describe the
momentum content of the initial wavefunction.
"""

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.nn.projectors import RowProjector
from neuralqx.nn.projectors import field


class Momentum(RowProjector, register=False):
    """Form a discrete Fourier sum over the translation orbit."""

    # Keep the integer momentum index fixed when JAX traces the row.
    mode: int = field(static=True, default=0)

    def connections(self, states):
        # Take the last axis as the periodic spin chain.
        length = states.shape[-1]
        # Collect every cyclic shift of every configuration.
        orbit = jnp.stack(
            [jnp.roll(states, r, axis=-1) for r in range(length)], axis=-2
        )
        # Use the conjugate translation character and group normalisation.
        phases = (
            jnp.exp(-2j * jnp.pi * self.mode * jnp.arange(length) / length) / length
        )
        # Apply the same phases to each orbit in the batch.
        return orbit, jnp.broadcast_to(phases, orbit.shape[:-1])


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Initialise a state without imposing translation symmetry.
    network = nqx.nn.RBM(space.size, hidden_features=8, complex_output=True, rngs=14)
    # Enumerate the sixteen spin patterns in the ring.
    basis = space.all_states()
    # Compute the total unprojected weight for normalisation.
    norm = jnp.sum(jnp.exp(2 * network(basis).real))

    # Resolve each discrete momentum k = 2 pi m / L.
    for m in range(space.size):
        # Apply the group average with the selected Fourier phases.
        model = Momentum(mode=m)(network)
        # Measure the norm of the resulting coherent sum.
        fraction = jnp.sum(jnp.exp(2 * model(basis).real)) / norm
        # A translation invariant wavefunction would lie wholly at m = 0.
        print(f"k = {m} * 2 pi / {space.size}   weight = {fraction:.6f}")


if __name__ == "__main__":
    main()
