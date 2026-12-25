<!--
Copyright (c) 2026 The neuraLQX Authors - All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Graphs and embeddings

Start with a square split along its diagonal. The first example writes each triangular boundary as a row of signed link coefficients. Add the rows and the diagonal disappears. Its two contributions have opposite signs because the faces share that link.

From the repository root, run

```sh
python examples_GH/graphs/oriented_plaquettes.py
```

For a visual example, run [edge_neighbours.py](edge_neighbours.py) and open `edge_neighbours.png`. The green vertices belong to the original graph. Each orange point represents a link. Dashed lines join links that share a vertex.

| Example | Calculation |
| --- | --- |
| [`oriented_plaquettes.py`](oriented_plaquettes.py) | Read the signed boundary of each face of a split square. |
| [`lattice_faces.py`](lattice_faces.py) | Compare elementary loops with composite circuits on three lattices. |
| [`periodic_cycles.py`](periodic_cycles.py) | Separate local squares from winding loops on a periodic lattice. |
| [`edge_neighbours.py`](edge_neighbours.py) | Draw the graph on which neighbouring link variables interact. |
| [`vertex_orientation.py`](vertex_orientation.py) | Measure the handedness of edge triples at a spatial vertex. |

The [connectivity guide](../../docs/concepts/graphs/connectivity.md) explains how loops are enumerated. To see the same signs at work on a state, compare the [Gauss defects of an open edge and a closed path](../u1_gauge_theory/open_and_closed_paths.py).

[All neuraLQX examples](../README.md)
