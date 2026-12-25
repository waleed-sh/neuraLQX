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

# Hilbert spaces and constraints

A strip of two plaquettes has seven links. At cutoff one, specifying two independent cyclic charges fixes all remaining link labels through Gauss law. The first example prints the nine resulting networks and singles out the shared link.

From the repository root, run

```sh
python examples_GH/hilbert_spaces/independent_fluxes.py
```

When comparing charge counts, pay attention to the conservation rule. At cutoff one, an imbalance of three vanishes modulo three but violates integer conservation. Changing the cutoff changes the cyclic group as well as the range of labels.

| Example | Calculation |
| --- | --- |
| [`independent_fluxes.py`](independent_fluxes.py) | Reconstruct a two-plaquette charge network from its free links. |
| [`integer_and_cyclic_gauss.py`](integer_and_cyclic_gauss.py) | Distinguish integer charge conservation from cyclic conservation. |
| [`matter_and_links.py`](matter_and_links.py) | Count the electric strings compatible with a pair of Z2 charges. |
| [`fixed_magnetisation.py`](fixed_magnetisation.py) | Count states of an Ising ring at fixed magnetisation. |
| [`cutoff_leakage.py`](cutoff_leakage.py) | Measure the probability lost by projecting a flux shift back to a small basis. |

See the [guide to constrained spaces](../../docs/concepts/hilbert/constraints.md) for the distinction between filtering a basis and constructing an admissible configuration. Continue with [sampling the two free fluxes](../sampling/gauge_flux_correlations.py).

[All neuraLQX examples](../README.md)
