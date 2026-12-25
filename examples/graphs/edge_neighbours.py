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


"""Draw the graph on which neighbouring link variables interact.

Each original edge becomes a dual vertex. Two dual vertices are neighbours
when their original edges meet. Every spoke of a star can exchange
with every other spoke."""

import matplotlib.pyplot as plt

import neuralqx as nqx


def main():
    # Create a star with four links meeting at one central vertex.
    graph = nqx.graph.SingleVertexGraph(4)

    # Choose the first link as the support of a local excitation.
    link = graph.index_to_edge(0)

    # Find the dual sites reachable in a single exchange with that link.
    neighbours = sorted(
        graph.map_edge_to_dual_vertex(edge) for edge in graph.dual_adjacency[link]
    )

    # Draw the dual couplings over the original links.
    figure, _ = graph.plot(
        layout="coordinates",
        include_dual=True,
        show=False,
        node_color="#83c5be",
        edge_color="#006d77",
        dual_color="#e29578",
        label_color="#006d77",
        figsize=(7, 6),
    )

    # Save a static figure so the example also works in a terminal.
    figure.savefig("edge_neighbours.png", dpi=180, bbox_inches="tight")
    # Release the plotting canvas after export.
    plt.close(figure)

    # Relate the figure to the edge numbers used by a sampler.
    print(f"Exchange partners of edge 0 in edge_neighbours.png  {neighbours}")


if __name__ == "__main__":
    main()
