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


"""Compare spatial volumes at fixed puncture areas in the U(1)³ model.

Give three incident edges unit fluxes. Moving the third flux out of
the plane of the first two changes the triple product. All three
puncture areas stay fixed during this change.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Place three outgoing edges along orthogonal spatial axes.
    origin = (0, 0, 0)
    # Use the actual Cartesian tangents for the orientation signs.
    graph = nqx.graph.Graph(
        [(origin, end) for end in [(1, 0, 0), (0, 1, 0), (0, 0, 1)]], is_planar=False
    )
    # Work in the unrestricted charge basis at the boundary of this star.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1, gauge_dimensions=3)
    # Build the spatial weak coupling geometry.
    model = nqx.lqx.LqxWCL4D(space)
    # Choose a surface punctured by all three links.
    area = model.get_area(graph.edges)
    # Measure the volume at their common endpoint.
    volume = model.get_volume(graph.edges[0].start)

    # Place the last internal flux in the plane, above it and below it.
    for third in ([1, 0, 0], [0, 0, 1], [0, 0, -1]):
        # Store one internal vector per graph edge.
        state = space.flatten(edges=jnp.array([[1, 0, 0], [0, 1, 0], third]))
        # Evaluate the two diagonal geometric observables.
        _, areas = area.get_conn_padded(state)
        # The absolute triple product makes the volume insensitive to reversal.
        _, volumes = volume.get_conn_padded(state)
        # Compare geometries with the same total area.
        print(
            f"third flux = {third}   area = {areas.sum():.3f}   volume = {volumes.sum():.3f}"
        )


if __name__ == "__main__":
    main()
