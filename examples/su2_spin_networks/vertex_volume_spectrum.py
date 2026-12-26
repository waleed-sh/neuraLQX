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


"""Diagonalise a single intertwiner block of the SU(2) volume.

Fix every K5 edge to the same spin. The local intertwiner space grows
with this spin, but an eigenproblem at one vertex only needs its own
channels. Compare the smallest and largest volumes across sectors.
"""

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx


def main():
    # Keep a reproducible spatial embedding for all spin sectors.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Allow edge spins up to three without enumerating the full Hilbert space.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=6)
    # Use the Ashtekar-Lewandowski volume in unit flux scale.
    model = nqx.lqx.LqxSU2(space)
    # Choose the first four-valent vertex.
    volume = model.get_volume(graph.vertices[0])

    # Increase the four incident spins together in steps of one half.
    for two_j in range(1, 7):
        # Supply an admissible channel completion for this colouring.
        state = space.complete_channels_for_edges([two_j] * graph.n_edges)
        # Construct only the block belonging to the selected edge spins.
        block = volume.fixed_sector_action(state, method="spectral")
        # Use unit channel vectors to recover the columns of the local operator.
        vectors = jnp.eye(len(block.channels))
        # Stack the images in the same order as the local basis.
        matrix = np.column_stack([block.apply(vector)[0] for vector in vectors])
        # Resolve the local volume eigenvalues, including zero modes.
        levels = np.linalg.eigvalsh(matrix)
        # Print roundoff-sized zero modes as zero.
        levels[np.abs(levels) < 1e-12] = 0
        # Show the range of geometries at fixed edge areas.
        print(
            f"j = {two_j / 2:.1f}   channels = {len(levels)}   volumes = {levels.round(5)}"
        )


if __name__ == "__main__":
    main()
