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


"""Fit a directly sampleable wavefunction to a classical Ising distribution.

Use the complete six-spin basis to minimise cross entropy with a known
Boltzmann distribution. Then generate independent strings and estimate
the density of domain walls from the trained model.
"""

import jax.numpy as jnp
import optax
from flax import nnx

import jax
import neuralqx as nqx


def cross_entropy(network, basis, target):
    """Compute cross entropy using the normalised autoregressive amplitudes."""
    # The log probability is twice the real part of the log amplitude.
    return -jnp.sum(target * 2 * network(basis).real)


@nnx.jit
def train_step(network, optimizer, basis, target):
    """Perform one exact likelihood update."""
    # Differentiate only the network's trainable parameters.
    loss, gradient = nnx.value_and_grad(cross_entropy)(network, basis, target)
    # Apply Adam while retaining its moment estimates.
    optimizer.update(network, gradient)
    # Return the pre-update loss for the training history.
    return loss


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Enumerate the spin strings for a full-batch likelihood calculation.
    basis = space.all_states(max_states=64)
    # Weight aligned neighbours more strongly at inverse temperature 0.8.
    bonds = jnp.sum(basis[:, :-1] * basis[:, 1:], axis=-1)
    # Normalise the ferromagnetic Boltzmann distribution.
    target = jax.nn.softmax(0.8 * bonds)
    # Use an autoregressive state with one conditional distribution per spin.
    network = nqx.nn.AutoregressiveRNN(
        space.size,
        hidden_features=16,
        local_states=(-1, 1),
        complex_output=False,
        rngs=42,
    )
    # Optimise the trainable NNX parameters, leaving the spin alphabet fixed.
    optimizer = nnx.Optimizer(network, optax.adam(0.025), wrt=nnx.Param)

    # Minimise the expected negative log probability over all spin patterns.
    for step in range(80):
        # Compile the loss gradient and optimiser update as one operation.
        loss = train_step(network, optimizer, basis, target)
        # Display the cross entropy in natural units at selected steps.
        if step in (0, 19, 39, 79):
            # The loss is measured before the corresponding update.
            print(f"step = {step:2d}   cross entropy = {loss:.5f}")

    # Draw independent spin strings from the learned conditional probabilities.
    draws = network.sample(jax.random.key(12), n_samples=4096)
    # Count antialigned neighbours across the whole sample.
    density = jnp.mean(draws[:, :-1] != draws[:, 1:])
    # Translate the learned distribution back into a physical observable.
    print(f"Sampled domain wall density = {density:.4f}")


if __name__ == "__main__":
    main()
