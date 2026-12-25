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


"""Tune a Jastrow wavefunction from staggered to aligned spins.

The sign of a nearest-neighbour coupling changes which spin patterns
carry the most Born weight. Compute the order parameter exactly.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Build a real Jastrow model with explicit pair couplings.
    network = nqx.nn.Jastrow(space.size, complex_output=False, rngs=3)
    # Remove the local magnetic field to preserve spin inversion.
    network.linear[...] = jnp.zeros_like(network.linear[...])
    # Connect only adjacent spins in the quadratic form.
    upper = jnp.eye(space.size, k=1, dtype=network.coupling.dtype)
    # Enumerate the spin configurations once for all coupling strengths.
    basis = space.all_states()
    # Measure alignment as the mean product of adjacent spins.
    alignment = jnp.mean(basis[:, :-1] * basis[:, 1:], axis=1)

    # Cross from antiferromagnetic to ferromagnetic correlations.
    for coupling in (-0.8, -0.2, 0.0, 0.2, 0.8):
        # Set both halves of the symmetric interaction matrix.
        network.coupling[...] = (coupling * (upper + upper.T))[..., None]
        # Normalise the squared amplitudes in log space.
        probability = jax.nn.softmax(2 * network(basis).real)
        # Average the nearest-neighbour correlation over the full basis.
        print(
            f"coupling = {coupling:+.1f}   alignment = {probability @ alignment:+.5f}"
        )


if __name__ == "__main__":
    main()
