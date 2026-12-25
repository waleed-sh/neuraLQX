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

# SU(2) spin networks

Begin by counting the states on the complete graph with five vertices. At a spin cutoff of one half, 64 admissible edge colourings give 140 spin networks. The extra states come from different ways to couple the same incident spins to a singlet.

From the repository root, run

```sh
python examples_GH/su2_spin_networks/intertwiner_multiplicities.py
```

Read [the two factor orderings](thiemann_orderings.py) before exploring [area in the kernel](area_in_kernel.py). The latter calculation restricts the area operator to a space of zero modes. This gives the range of expectations allowed within that space without selecting a particular linear combination of zero modes.

## States and geometry

| Example | Calculation |
| --- | --- |
| [`intertwiner_multiplicities.py`](intertwiner_multiplicities.py) | Count how many spin networks share the same K5 edge colouring. |
| [`area_spectrum.py`](area_spectrum.py) | Resolve the degeneracy of an SU(2) area measurement. |
| [`vertex_volume_spectrum.py`](vertex_volume_spectrum.py) | Diagonalise a single intertwiner block of the SU(2) volume. |
| [`volume_wave_packet.py`](volume_wave_packet.py) | Measure the volume spread of a wave packet in intertwiner space. |
| [`embedding_dependence.py`](embedding_dependence.py) | Change the embedding of K5 while keeping its spins fixed. |

## Holonomies and constraints

| Example | Calculation |
| --- | --- |
| [`peter_weyl_holonomy.py`](peter_weyl_holonomy.py) | Couple a fundamental matrix element to a Peter-Weyl link state. |
| [`wilson_loop_fusion.py`](wilson_loop_fusion.py) | Fuse fundamental SU(2) Wilson loops on a single square. |
| [`imaginary_time_filter.py`](imaginary_time_filter.py) | Filter a tetrahedral spin network towards small curvature. |
| [`thiemann_orderings.py`](thiemann_orderings.py) | Find the common null spaces of two Euclidean constraint orderings. |
| [`area_in_kernel.py`](area_in_kernel.py) | Find the range of area expectations inside the Euclidean kernel. |

The [SU(2) model guide](../../docs/concepts/lqx/su2.md) describes the geometric operators and the Euclidean Hamilton constraint. Compare the exact calculations with a [variational search on K5](../variational_monte_carlo/su2_thiemann.py).

[All neuraLQX examples](../README.md)
