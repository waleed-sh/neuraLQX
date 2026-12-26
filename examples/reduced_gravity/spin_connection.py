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


"""Separate spin connection terms on a spherical lattice.

A localised change in radial flux affects finite differences at nearby
vertices. Measure its contribution to the diagonal Hamilton constraint
with and without the spin connection terms.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Provide ample radial links on either side of the excitation.
    graph = nqx.graph.HalfLadderGraph(10, connected=False)
    # Retain a symmetric set of radial and transverse flux labels.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=8)
    # Use a fixed even step in the Bojowald-Swiderski regularisation.
    model = nqx.lqx.LqxSphericalBoSw(space, immirzi=0.8, delta=2)
    # Begin with a homogeneous radial geometry.
    background = jnp.full((space.size,), 2, dtype=space.dtype)
    # Excite one radial edge in the middle of the chain.
    state = background.at[space.layout.edge_site(graph.edges_k[5])].set(5)

    # Compare the two diagonal elements in radial order.
    for index, vertex in enumerate(model.inner_vertices, start=2):
        # Extend the background beyond the chain when taking finite differences.
        full = model.spherical_hamiltonian_on_vertex(
            vertex, include_gamma_terms=True, outer_km_constant=2, outer_kp_constant=2
        )
        # Retain only the terms independent of the spin connection.
        bare = model.spherical_hamiltonian_on_vertex(
            vertex, include_gamma_terms=False, outer_km_constant=2, outer_kp_constant=2
        )
        # Form the difference of the two operators on this row.
        columns, amplitudes = (full - bare).get_conn_padded(state)
        # Isolate all paths returning to the input configuration.
        diagonal = jnp.all(columns == state, axis=-1)
        # Resolve the correction as a function of distance from the excitation.
        print(
            f"radial vertex = {index}   diagonal correction = {amplitudes[diagonal].sum().real:+.6f}"
        )


if __name__ == "__main__":
    main()
