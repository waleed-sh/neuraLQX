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

# Symmetries and projections

A projection selects part of a wavefunction. Start by decomposing a complex state under charge reversal and measuring the fraction of its norm in each parity sector. The momentum example extends the same idea to a sum over translations.

From the repository root, run

```sh
python examples_GH/symmetry/charge_parity.py
```

Distinguish the probability of passing a selection from the probability of an outcome after selection. In [nonvacuum_area.py](nonvacuum_area.py), spin networks can have zero area on the chosen surface even if other links carry spin.

| Example | Calculation |
| --- | --- |
| [`charge_parity.py`](charge_parity.py) | Decompose a complex wavefunction into charge-parity sectors. |
| [`momentum_sectors.py`](momentum_sectors.py) | Resolve lattice momentum on a ring of four spins. |
| [`blockade_mask.py`](blockade_mask.py) | Remove adjacent excitations with a diagonal projector. |
| [`gauss_sector_weight.py`](gauss_sector_weight.py) | Measure gauge invariant weight in a product-space wavefunction. |
| [`nonvacuum_area.py`](nonvacuum_area.py) | Condition an SU(2) area distribution on a nonempty spin network. |

Read the [guide to wavefunction projectors](../../docs/concepts/networks/symmetries.md) or work through the [symmetry notebook](../../docs/tutorials/notebooks/symmetry-projections.ipynb). To train entirely in a selected sector, try [the odd flux calculation](../variational_monte_carlo/odd_flux_sector.py).

[All neuraLQX examples](../README.md)
