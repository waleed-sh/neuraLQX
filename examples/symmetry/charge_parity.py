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


"""Decompose a complex wavefunction into charge-parity sectors.

A coherent sum or difference of the two amplitudes isolates the even
or odd component. Its squared norm gives the weight of that sector.
"""

import jax.numpy as jnp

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
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Represent both magnitudes and relative phases of the circulating states.
    network = nqx.nn.MLP(space.size, hidden_features=(12,), complex_output=True, rngs=3)
    # Retain the five gauge invariant circulations in this orientation.
    basis = jnp.repeat(space.local_space.all_values()[:, None], graph.n_edges, axis=1)
    # Compute the norm before projection, restricted to these circulations.
    norm = jnp.sum(jnp.exp(2 * network(basis).real))

    # Project before exponentiating the final log amplitudes.
    for sign, label in [(1, "even"), (-1, "odd")]:
        # Reuse the same underlying network in both sectors.
        projected = ChargeParity(sign=sign)(network)
        # Sum Born weights only after the two amplitudes interfere.
        weight = jnp.sum(jnp.exp(2 * projected(basis).real)) / norm
        # Quote the share of the initial norm carried by this sector.
        print(f"{label:4} sector weight = {weight:.6f}")


if __name__ == "__main__":
    main()
