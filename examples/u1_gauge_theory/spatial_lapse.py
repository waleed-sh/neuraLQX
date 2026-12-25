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


"""Localise a spatial weak coupling constraint with a lapse profile.

Weight the five vertices of K5 differently and resolve their individual
contributions to the positive local sum on one charge network. A zero
lapse removes a vertex from this objective.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Put three cyclic charge components on the ten links.
    space = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=3, auto_constraint=True
    )
    # Choose a discrete lapse with support near the first vertex.
    lapse = dict(zip(graph.vertices, (1.0, 0.75, 0.5, 0.25, 0.0), strict=True))
    # Bind the lapse profile to the 3+1 model.
    model = nqx.lqx.LqxWCL4D(space, lapses=lapse)
    # Select one fixed geometry for the full comparison.
    ket = space.random_state(jax.random.key(87), size=1)[0]

    # Measure a separate squared ket norm at every contributing vertex.
    for position, vertex in enumerate(graph.vertices):
        # Request a local adjoint with its vertex lapse included.
        adjoint = model.thiemann_regularized_constraint(
            vertex, adjoint=True, apply_lapse=True
        )
        # Merge identical output configurations before measuring the norm.
        _, coefficients = adjoint.get_conn_coalesced(ket)
        # The ket norm weights each vertex with the square of its lapse.
        norm_squared = jnp.vdot(coefficients, coefficients).real
        # Compare local costs for the selected spatial lapse profile.
        print(
            f"vertex = {position}   lapse = {lapse[vertex]:.2f}   local residual = {norm_squared:.6f}"
        )


if __name__ == "__main__":
    main()
