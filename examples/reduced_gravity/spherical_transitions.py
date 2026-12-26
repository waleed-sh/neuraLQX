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


"""Resolve the local moves of the Bojowald-Swiderski Hamilton constraint.

Group ket transitions by the radial and transverse labels they change.
The squared norm of each group measures its contribution to the local
constraint residual of this basis state.
"""

from collections import defaultdict

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Create a radial chain with a central interior vertex.
    graph = nqx.graph.HalfLadderGraph(6)
    # Keep all shifted charges within the cutoff for the chosen ket.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=8)
    # Choose a two-unit radial step.
    model = nqx.lqx.LqxSphericalBoSw(space, delta=2)
    # Select the central Hamilton constraint with both neighbouring links.
    local = model.spherical_hamiltonian_on_vertex(graph.vertices_k[3])

    # Prepare a homogeneous ket away from zero flux.
    ket = jnp.full((space.size,), 3, dtype=space.dtype)
    # A row of the adjoint gives conjugated amplitudes of the desired ket action.
    targets, amplitudes = local.adjoint.get_conn_padded(ket)
    # Combine contributions to the same final configuration before squaring.
    targets, amplitudes = nqx.operator.coalesce_connections(targets, amplitudes)

    # Assign radial and transverse labels in their geometric order.
    labels = {space.layout.edge_site(e): f"k{i}" for i, e in enumerate(graph.edges_k)}
    # Include the transverse variables in the same site lookup.
    labels.update(
        {space.layout.edge_site(e): f"mu{i}" for i, e in enumerate(graph.edges_mu)}
    )
    # Accumulate the squared residual by the support of the transition.
    weights = defaultdict(float)
    # Exclude zero-amplitude padding slots.
    for target, value in zip(
        targets[amplitudes != 0], amplitudes[amplitudes != 0], strict=True
    ):
        # Locate all labels changed by this transition.
        support = tuple(labels[i] for i in jnp.flatnonzero(target != ket).tolist())
        # The phase of the adjoint row drops out of the squared norm.
        weights[support] += float(abs(value) ** 2)

    # Show how much each family contributes to the residual.
    for support, weight in sorted(weights.items()):
        # An empty support denotes the diagonal term.
        print(f"{', '.join(support) or 'diagonal':18}   squared norm = {weight:.5f}")


if __name__ == "__main__":
    main()
