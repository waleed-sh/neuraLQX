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

# U(1) gauge theory

A flux translation along one link can leave charge defects at its endpoints. A translation around a complete plaquette closes the string. The first example evaluates the Gauss penalty after each operation on the same initial vacuum.

From the repository root, run

```sh
python examples_GH/u1_gauge_theory/open_and_closed_paths.py
```

The first three calculations use one charge per link. The geometry examples use three internal components. In [spatial_volume.py](spatial_volume.py), compare networks with equal puncture areas and track what happens to the volume as the third flux changes direction.

## Charge and curvature

| Example | Calculation |
| --- | --- |
| [`open_and_closed_paths.py`](open_and_closed_paths.py) | Locate the Gauss defects of an open holonomy. |
| [`bf_ground_state.py`](bf_ground_state.py) | Diagonalise the Abelian BF curvature in the physical sector. |
| [`flux_quench.py`](flux_quench.py) | Follow a flux loop after a sudden change in magnetic coupling. |

## Planar and spatial geometry

| Example | Calculation |
| --- | --- |
| [`planar_volume.py`](planar_volume.py) | Rotate one internal flux at a planar vertex in the U(1)³ model. |
| [`planar_thiemann_moves.py`](planar_thiemann_moves.py) | Resolve the planar Euclidean constraint into loop translations. |
| [`spatial_volume.py`](spatial_volume.py) | Compare spatial volumes at fixed puncture areas in the U(1)³ model. |
| [`surface_fluctuations.py`](surface_fluctuations.py) | Measure correlations between overlapping surfaces on a spatial graph. |
| [`spatial_lapse.py`](spatial_lapse.py) | Localise a spatial weak coupling constraint with a lapse profile. |

Read about [charge cutoffs and holonomies](../../docs/concepts/lqx/u1.md), then train [a single-component BF state](../variational_monte_carlo/abelian_bf.py) or [a three-component state](../variational_monte_carlo/three_component_bf.py).

[All neuraLQX examples](../README.md)
