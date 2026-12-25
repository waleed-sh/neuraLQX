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


"""Find the common null spaces of two Euclidean constraint orderings.

On a small K5 basis, build each vertex matrix once. Reversing the
order of H_v and its adjoint changes which local kernels must intersect.
Sum the positive products before counting global zero modes.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Fix the tangent orientations with a reproducible embedding.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Limit the exact basis to spins zero and one half.
    space = nqx.hilbert.SU2Hilbert(
        graph, two_j_max=1, exact=True, max_exact_states=1000
    )
    # Compile the Euclidean action for this fixed graph.
    model = nqx.lqx.LqxSU2(space, hamiltonian_backend="table")

    # Accumulate the two sums separately to avoid cross terms between vertices.
    standard = np.zeros((space.dimension, space.dimension), dtype=complex)
    # The alternative ordering acts with H_v on the ket first.
    alternative = np.zeros_like(standard)
    # Construct one local Hamilton constraint at a time.
    for vertex in model.admissible_vertices:
        # Obtain the unsquared Euclidean matrix in spin network order.
        local = np.asarray(model.thiemann_regularized_constraint(vertex).to_dense())
        # Penalise the norm of the adjoint acting on the state.
        standard += local @ local.conj().T
        # Penalise the norm of the original action instead.
        alternative += local.conj().T @ local

    # Count eigenvalues that vanish to numerical precision in each ordering.
    for label, objective in [("H H†", standard), ("H† H", alternative)]:
        # Measure energies relative to the spectral scale of this sum.
        levels = np.linalg.eigvalsh(objective)
        # Use a relative threshold to separate the numerical kernel.
        positive = levels[levels > 1e-10 * levels[-1]]
        # Report the common kernel dimension and the first nonzero cost.
        print(
            f"{label}   zero modes = {len(levels) - len(positive)}   gap = {positive[0]:.6g}"
        )


if __name__ == "__main__":
    main()
