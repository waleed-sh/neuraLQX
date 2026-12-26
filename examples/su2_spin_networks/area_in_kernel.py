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


"""Find the range of area expectations inside the Euclidean kernel.

The common kernel of the local constraints is degenerate. Compress
a surface area into this subspace to find the smallest and largest
expectations compatible with the constraints at this cutoff.
"""

import numpy as np
from scipy.linalg import null_space

import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Enumerate the finite gauge invariant spin network basis.
    space = nqx.hilbert.SU2Hilbert(
        graph, two_j_max=1, exact=True, max_exact_states=1000
    )
    # Use the local Euclidean constraints without an extra lapse profile.
    model = nqx.lqx.LqxSU2(space, hamiltonian_backend="table")
    # Stack all local maps so a null vector solves every vertex equation.
    stack = np.vstack(
        [
            np.asarray(model.thiemann_regularized_constraint(v).to_dense())
            for v in model.admissible_vertices
        ]
    )
    # Find an orthonormal basis for the common kernel with a relative singular-value cutoff.
    kernel = null_space(stack, rcond=1e-10)

    # Choose the four punctures surrounding one vertex.
    area = model.get_area(graph.edges_at(graph.vertices[0]))
    # Use the diagonal representation to avoid another dense global matrix.
    _, values = area.get_conn_padded(space.all_states(max_states=1000))
    # Multiply by area and project back into the solution subspace.
    compressed = kernel.conj().T @ (
        np.asarray(values).sum(axis=-1, keepdims=True) * kernel
    )
    # Extremal eigenvalues bound the expectation on every normalised solution.
    levels = np.linalg.eigvalsh(compressed)
    # Remove roundoff at the zero eigenvalue of this positive observable.
    levels[np.abs(levels) < 1e-12] = 0
    # Report the dimension and the two variational bounds in flux units.
    print(
        f"Kernel dimension = {kernel.shape[1]}   area range = [{levels[0]:.6f}, {levels[-1]:.6f}]"
    )


if __name__ == "__main__":
    main()
