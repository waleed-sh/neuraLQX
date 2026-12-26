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


"""Build a charge-reversal invariant network with Flax NNX.

Share the hidden layer between the two signs of the input and average
the features before the readout. Evaluate the relative probabilities
of clockwise and anticlockwise fluxes.
"""

import jax.numpy as jnp
from flax import nnx

import jax
import neuralqx as nqx


class EvenFlux(nqx.nn.LogWavefunction):
    """Average two hidden representations related by charge reversal."""

    def __init__(self, size, *, rngs):
        # Encode either orientation using the same parameters.
        self.encoder = nqx.nn.layers.Linear(size, 12, rngs=rngs)
        # Map the invariant features to a single real log amplitude.
        self.readout = nqx.nn.layers.Linear(12, 1, rngs=rngs)

    def __call__(self, states):
        # Convert integer labels to the precision of the dense layers.
        x = states.astype(jnp.float32)
        # A nonlinear activation keeps information about the flux magnitude.
        even = (jax.nn.silu(self.encoder(x)) + jax.nn.silu(self.encoder(-x))) / 2
        # Preserve any leading batch axes.
        return self.readout(even)[..., 0]


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Initialise a single shared set of trainable weights.
    model = EvenFlux(space.size, rngs=nnx.Rngs(17))
    # A uniform flux along the oriented ring is a closed circulation.
    charges = space.local_space.all_values()
    # Create one charge network for each circulation.
    loops = jnp.repeat(charges[:, None], graph.n_edges, axis=1)
    # Normalise inside the five-dimensional circulating sector.
    probability = jax.nn.softmax(2 * model(loops))
    # Resolve the probabilities by the signed circulation.
    for charge, weight in zip(charges, probability, strict=True):
        # Opposite circulations receive equal weights by construction.
        print(f"circulation = {charge:+d}   probability = {weight:.6f}")


if __name__ == "__main__":
    main()
