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


"""Locate the Gauss defects of an open holonomy.

Compare a single link, an open pair of links and a complete plaquette.
The connected column in the vacuum row carries opposite charges at the
two ends of an open path. The endpoint contributions cancel on closure.
"""

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Order the corners counterclockwise so all four links follow the path.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Create an oriented square.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Keep all charge sectors so open strings can leave the vacuum sector.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Construct the one-component weak coupling model.
    model = nqx.lqx.LqxWCL1D(space)

    # Start the path with one elementary holonomy.
    link = model.get_holonomy(graph.edges[0])
    # Extend it across the next edge by operator composition.
    corner = link @ model.get_holonomy(graph.edges[1])
    # Use the traversal signs of the complete plaquette for the closed path.
    loop = model.minimal_loop_holonomy(graph.dressed_minimal_loops()[0])

    # Measure the sum of squared integer imbalances at the vertices.
    gauss = model.gauss_constraint()
    # Choose the row representing zero flux everywhere.
    vacuum = jnp.zeros(space.size, dtype=space.dtype)
    # Follow each path from that row.
    for name, path in [("edge", link), ("corner", corner), ("loop", loop)]:
        # Each path has one connected charge configuration.
        columns, _ = path.get_conn_padded(vacuum)
        # Evaluate the diagonal Gauss penalty there.
        _, violation = gauss.get_conn_padded(columns[0])
        # Show how the path length and closure affect the penalty.
        print(
            f"{name:6}  flux = {columns[0].tolist()}   Gauss penalty = {violation.sum():.0f}"
        )


if __name__ == "__main__":
    main()
