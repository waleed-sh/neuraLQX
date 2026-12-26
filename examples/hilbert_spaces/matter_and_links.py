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


"""Count the electric strings compatible with a pair of Z2 charges.

Binary link fields and vertex occupations share one configuration. A
charge must be the endpoint of an odd number of occupied links. On a
square the charges can be connected along either side of the loop.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Create a single plaquette with four vertices and four links.
    graph = nqx.graph.Grid2D(2, 2)
    # Allow a link flux or a matter occupation to be zero or one.
    bit = nqx.hilbert.ExplicitLocalSpace((0, 1))
    # Store the gauge field on edges and the matter field on vertices.
    domains = nqx.hilbert.HeterogeneousLocalSpace(edge=bit, vertex=bit)
    # Combine both fields in a single Hilbert space.
    space = nqx.hilbert.HeterogeneousHilbert(graph, domains)

    # Determine which links touch each vertex in the graph's own ordering.
    incidence = jnp.array(
        [[int(e in graph.edges_at(v)) for e in graph.edges] for v in graph.vertices]
    )

    # Express the local Z2 Gauss law for a batch of configurations.
    def gauss_law(states):
        # Recover the two physical fields from the flat sample axis.
        fields = space.view(states)
        # A vertex charge is the sum of its adjacent electric fields modulo two.
        return jnp.all((fields.edges @ incidence.T) % 2 == fields.vertices, axis=-1)

    # Restrict the full product space with the batched constraint.
    physical = space.with_constraint(
        nqx.hilbert.CallableDiscreteConstraint(gauss_law, name="Z2 Gauss law")
    )
    # Enumerate just the 2^8 field configurations of this example.
    basis = space.all_states(max_states=256)
    # Separate the fields again after imposing Gauss law.
    fields = space.view(basis[physical.is_valid(basis)])

    # Place two static charges at opposite corners.
    charges = jnp.array([int(v.x == v.y) for v in graph.vertices])
    # Select only the strings with these endpoints.
    strings = fields.edges[jnp.all(fields.vertices == charges, axis=-1)]
    # Display each path as a sequence of occupied link indices.
    for string in strings:
        # Each nonzero entry carries one unit of Z2 electric flux.
        print("Occupied links", jnp.flatnonzero(string).tolist())


if __name__ == "__main__":
    main()
