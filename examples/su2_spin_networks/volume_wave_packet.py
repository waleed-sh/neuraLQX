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


"""Measure the volume spread of a wave packet in intertwiner space.

A Gaussian superposition of recoupling channels need not be a volume
eigenstate. Use shifted rational quadrature to apply the local volume
directly to the packet and obtain its first two moments.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Fix the spatial embedding before constructing the local orientation signs.
    graph = nqx.graph.K5Graph()
    # Select a single high-spin sector without building the global basis.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=8, random_init="vacuum")
    # Complete the spin-four edge colouring with admissible channels.
    network = space.complete_channels_for_edges([8] * graph.n_edges)
    # Choose the volume at one vertex.
    model = nqx.lqx.LqxSU2(space)
    # Use the local action to stay within the fixed spin sector.
    volume = model.get_volume(graph.vertices[0])
    # Approximate the matrix function with a sum of shifted solves.
    block = volume.fixed_sector_action(network, method="srq", order=96, step=0.75)

    # Centre the packet halfway through the list of allowed channels.
    offset = jnp.arange(len(block.channels)) - (len(block.channels) - 1) / 2
    # Change the width in units of the channel spacing.
    for width in (0.5, 1.0, 2.0):
        # Prepare a real Gaussian superposition.
        packet = jnp.exp(-0.5 * (offset / width) ** 2)
        # Normalise it in the local orthonormal basis.
        psi = packet / jnp.linalg.norm(packet)
        # One operator action suffices for both moments.
        image, _ = block.apply(psi)
        # Project onto the initial packet to get the mean.
        mean = jnp.vdot(psi, image).real
        # The orthogonal part has norm equal to the standard deviation.
        spread = jnp.linalg.norm(image - mean * psi)
        # Compare quantum fluctuations at the three widths.
        print(
            f"width = {width:.1f}   mean volume = {mean:.5f}   standard deviation = {spread:.5f}"
        )


if __name__ == "__main__":
    main()
