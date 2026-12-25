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

Use a circular convolution on a ring of eight spins. Fourier transforming
each configuration before taking the Born average gives the intensity at
each lattice momentum.
"""

import numpy as np

import jax
import neuralqx as nqx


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
    network = nqx.nn.CNN((length,), features=(8, 8), kernel_size=3, rngs=9)
    # Enumerate every periodic spin pattern.
    basis = space.all_states(max_states=256)
    # Weight the patterns with the initial neural state's Born probabilities.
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
