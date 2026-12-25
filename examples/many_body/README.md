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

# Quantum many-body systems

These finite systems keep the basis small enough to inspect a whole spectrum or propagate a state in time. In the first example, the six links of an open chain carry six spins. The distance-one correlation averages five pairs, while the largest separation contains just the two end spins.

From the repository root, run

```sh
python examples_GH/many_body/ising_correlations.py
```

Look at the sign of the energies and the probability on the end sites in [the dimerised chain](ssh_edge_modes.py). The two states nearest zero have support concentrated at the boundaries.

## Spin systems

| Example | Calculation |
| --- | --- |
| [`ising_correlations.py`](ising_correlations.py) | Measure zero-temperature correlations in a transverse-field Ising chain. |
| [`frustrated_triangle.py`](frustrated_triangle.py) | Resolve the low-temperature entropy of a frustrated Ising triangle. |
| [`heisenberg_entanglement.py`](heisenberg_entanglement.py) | Calculate the half-chain entropy of an antiferromagnetic spin singlet. |
| [`cluster_chain.py`](cluster_chain.py) | Implement a three-spin cluster Hamiltonian as a JAX row kernel. |
| [`rydberg_blockade.py`](rydberg_blockade.py) | Study revivals of a Néel state in a periodic PXP chain. |

## Particles on a lattice

| Example | Calculation |
| --- | --- |
| [`bose_hubbard_dimer.py`](bose_hubbard_dimer.py) | Follow number squeezing in a two-site Bose-Hubbard system. |
| [`hard_core_transport.py`](hard_core_transport.py) | Propagate one hard-core boson from the end of a chain. |
| [`ssh_edge_modes.py`](ssh_edge_modes.py) | Locate the end modes of a finite Su-Schrieffer-Heeger chain. |

Compare the exact Ising result with [variational Monte Carlo on the same chain](../variational_monte_carlo/ising_chain.py). For the operator interface used by the cluster model, see [constructing operators](../../docs/concepts/operators/construction.md).

[All neuraLQX examples](../README.md)
