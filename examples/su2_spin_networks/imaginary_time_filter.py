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


"""Filter a tetrahedral spin network towards small curvature.

Apply the exponential of the negative curvature operator to the vacuum
in imaginary time. Convert the JAX sparse matrix to SciPy coordinates
and measure how an initially empty surface acquires area.
"""

from itertools import combinations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import expm_multiply

import neuralqx as nqx


def main():
    # Label the four spatial corners of a tetrahedron.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    # Form all six edges and four triangular faces.
    graph = nqx.graph.Graph(list(combinations(vertices, 2)), is_planar=False)
    # Retain representations through spin one in a finite exact basis.
    space = nqx.hilbert.SU2Hilbert(
        graph, two_j_max=2, exact=True, max_exact_states=1000
    )
    # Use the mean Wilson defect over all four triangular faces.
    model = nqx.lqx.LqxSU2(space)
    # Materialise only the nonzero entries of the curvature.
    sparse = model.curvature_constraint.to_sparse(max_states=1000)
    # Pass the coordinate data to SciPy for the exponential action.
    matrix = coo_matrix(
        (np.asarray(sparse.data), np.asarray(sparse.indices).T), shape=sparse.shape
    ).tocsr()
    # Identify the vacuum by its zero edge spins.
    basis = space.all_states(max_states=1000)
    # Prepare its unit coefficient vector in the exact basis.
    vacuum = np.all(np.asarray(space.edge_spins(basis)) == 0, axis=1).astype(float)
    # Measure the area of a single puncture.
    _, area = model.get_area([graph.edges[0]]).get_conn_padded(basis)

    # Propagate without forming a dense matrix exponential.
    evolved = expm_multiply(-matrix, vacuum, start=0, stop=8, num=9)
    # Normalise separately because imaginary-time evolution changes the norm.
    for time, wave in enumerate(evolved):
        # Divide out the decaying total amplitude.
        psi = wave / np.linalg.norm(wave)
        # Evaluate the remaining Wilson defect.
        curvature = np.vdot(psi, matrix @ psi).real
        # Weight the area eigenvalues by their time-dependent occupations.
        mean_area = np.abs(psi) ** 2 @ np.asarray(area).sum(axis=-1)
        # Show the changing geometry together with the filter objective.
        print(f"time = {time}   curvature = {curvature:.6f}   area = {mean_area:.6f}")


if __name__ == "__main__":
    main()
