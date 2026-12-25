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


"""Resolve the planar Euclidean constraint into loop translations.

The 2+1 construction uses pairs of loops through a vertex. Coalesce
all paths with the same final charge network before grouping the ket
transitions by the internal U(1) component they change.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Arrange four plaquettes around a single interior vertex.
    graph = nqx.graph.Grid2D(3, 3)
    # Allow three independently conserved cyclic charges on each link.
    space = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=2, gauge_dimensions=3, auto_constraint=True
    )
    # Use the planar weak coupling geometry.
    model = nqx.lqx.LqxWCL3D(space)
    # Locate the only vertex with four incident edges.
    centre = next(v for v in graph.vertices if graph.valence(v) == 4)
    # Construct the unsquared local Hamilton constraint.
    constraint = model.thiemann_regularized_constraint(centre)
    # Prepare a reproducible gauge invariant ket.
    ket = space.random_state(jax.random.key(12), size=1)[0]
    # A row of H† gives the conjugated amplitudes of H acting on the ket.
    targets, values = constraint.adjoint.get_conn_coalesced(ket)
    # Restore the component axis of the flux differences.
    changes = space.view(targets - ket).edges

    # Resolve the norm carried by each of the three internal directions.
    for component in range(3):
        # A translated loop changes several links in just one component.
        active = jnp.any(changes[..., component] != 0, axis=-1)
        # Interference was already included by combining identical targets.
        weight = jnp.sum(jnp.abs(values[active]) ** 2)
        # Show the number and strength of the surviving translations.
        print(
            f"component = {component}   transitions = {active.sum()}   squared norm = {weight:.6f}"
        )


if __name__ == "__main__":
    main()
