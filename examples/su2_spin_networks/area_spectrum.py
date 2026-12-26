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


"""Resolve the degeneracy of an SU(2) area measurement.

Choose a small surface enclosing one K5 vertex. At cutoff j = 1/2,
the singlet condition permits only an even number of nonzero punctures
on this surface. Count the levels in the full gauge invariant basis.
"""

import numpy as np

import neuralqx as nqx


def main():
    # Use a four-valent graph with a small exact spin network basis.
    graph = nqx.graph.K5Graph()
    # Retain the vacuum and spin one half on every edge.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1, exact=True)
    # Work in dimensionless units with unit flux scale.
    model = nqx.lqx.LqxSU2(space, flux_scale=1.0)

    # Specify the surface by the four edges leaving its interior.
    surface = graph.edges_at(graph.vertices[0])
    # Build the area from the Casimirs of the puncturing edges.
    area = model.get_area(surface)
    # Generate every admissible spin and channel assignment.
    basis = space.all_states(max_states=1000)
    # Read the area eigenvalue in every row of this diagonal operator.
    _, elements = area.get_conn_padded(basis)

    # Group equal eigenvalues while ignoring floating-point roundoff.
    levels, counts = np.unique(
        np.round(np.asarray(elements).sum(axis=-1), 8), return_counts=True
    )
    # Resolve the spectrum with the intertwiner multiplicity included.
    for level, count in zip(levels, counts, strict=True):
        # The degeneracy counts spin networks on the entire graph.
        print(f"area = {level:.6f}   degeneracy = {count}")


if __name__ == "__main__":
    main()
