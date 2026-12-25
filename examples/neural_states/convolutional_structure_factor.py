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


"""Resolve the static structure factor of a periodic convolutional state.

Minimise the classical free energy of an antiferromagnetic Ising ring
at unit temperature. Look for an intensity peak at momentum pi as the
periodic convolutions learn to favour alternating spins.
"""

import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

import jax
import neuralqx as nqx


def free_energy(network, basis, energies):
    """Evaluate the energy minus the entropy at unit temperature."""
    # Convert the real log amplitudes into a normalised log distribution.
    log_p = jax.nn.log_softmax(2 * network(basis).real)
    # Sum p(s) [E(s) + log p(s)] over every spin pattern.
    return jnp.sum(jnp.exp(log_p) * (energies + log_p))


@nnx.jit
def relax(network, optimizer, basis, energies):
    """Lower the free energy using an exact gradient on the ring."""
    # Backpropagate through the normalisation over configurations.
    gradient = nnx.grad(free_energy)(network, basis, energies)
    # Update the convolution kernels and the shared readout.
    optimizer.update(network, gradient)


def main():
    # Close a chain of eight spins into a ring.
    length = 8
    # Keep the physical order of the links as the convolution axis.
    graph = nqx.graph.Graph(
        [((i, 0, 0), ((i + 1) % length, 0, 0)) for i in range(length)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Convolve along the periodic direction and pool over translations.
    network = nqx.nn.CNN(
        (length,), features=(8, 8), kernel_size=3, complex_output=False, rngs=9
    )
    # Enumerate every periodic spin pattern.
    basis = space.all_states(max_states=256)
    # A positive coupling favours opposing spins, including the closing bond.
    energies = jnp.sum(basis * jnp.roll(basis, 1, axis=-1), axis=-1)
    # Use Adam to lower the free energy of this finite ensemble.
    optimizer = nnx.Optimizer(network, optax.adam(0.015), wrt=nnx.Param)
    # Represent the thermal distribution with a short variational fit.
    for _ in range(80):
        # Reuse the complete basis and its fixed energy table.
        relax(network, optimizer, basis, energies)
    # Weight the patterns with the fitted neural state's Born probabilities.
    weights = jax.nn.softmax(2 * network(basis).real)
    # Take one real Fourier transform per configuration.
    modes = np.fft.rfft(basis, axis=1)
    # Use the convention S(k) = <|Z(k)|²> / L.
    intensities = np.asarray(weights) @ np.abs(modes) ** 2 / length
    # Display the independent momenta from zero through pi.
    for k, intensity in enumerate(intensities):
        # The final mode describes staggered spin order.
        print(f"k/pi = {2 * k / length:.2f}   S(k) = {intensity:.5f}")


if __name__ == "__main__":
    main()
