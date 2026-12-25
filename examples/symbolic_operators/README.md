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

# Symbolic operators

Build operators by specifying which configurations a term acts on, how it changes their labels and which matrix element accompanies the change. The boson example puts a finite ceiling on occupation. Inspect the commutator on the highest state to see the effect of this boundary.

From the repository root, run

```sh
python examples_GH/symbolic_operators/boson_ladder.py
```

For a lattice gauge calculation, follow [the electric string](gauss_sources.py) from one endpoint to the other, then [vary the coupling of a plaquette](kogut_susskind.py) and compare the electric fluctuations with the excitation gap.

| Example | Calculation |
| --- | --- |
| [`boson_ladder.py`](boson_ladder.py) | Expose the cutoff correction to the boson commutator. |
| [`flux_weighted_hopping.py`](flux_weighted_hopping.py) | Build a symmetric hopping term from source and target fluxes. |
| [`clock_rotor.py`](clock_rotor.py) | Thread a phase through a cyclic charge ladder. |
| [`plaquette_exchange.py`](plaquette_exchange.py) | Find the resonating states of a square ring exchange. |
| [`gauss_sources.py`](gauss_sources.py) | Measure the charge at every vertex of an electric string. |
| [`kogut_susskind.py`](kogut_susskind.py) | Scan the coupling of a bounded U(1) Kogut-Susskind plaquette. |
| [`dual_bond_iterator.py`](dual_bond_iterator.py) | Extend the symbolic language with a graph-based bond iterator. |

The [symbolic operator guide](../../docs/concepts/operators/symbolic/index.md) explains the construction steps. For a longer calculation, follow the [symbolic operators notebook](../../docs/tutorials/notebooks/symbolic-operators.ipynb).

[All neuraLQX examples](../README.md)
