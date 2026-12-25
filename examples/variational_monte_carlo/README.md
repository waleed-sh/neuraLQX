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

# Variational Monte Carlo

The Abelian BF example has a known solution. At cutoff two there are five possible fluxes around one square. A flat state gives each circulation the same amplitude. Watch the curvature fall during optimisation, then compare the measured probabilities with one fifth.

From the repository root, run

```sh
python examples_GH/variational_monte_carlo/abelian_bf.py
```

For a second starting point, [the Ising chain](ising_chain.py) reports both a Monte Carlo estimate and the energy of the same network evaluated over the full basis. Sampling fluctuations can place an estimate below the ground energy. The full-basis expectation is the quantity subject to the variational bound.

## Building the optimisation loop

| Example | Calculation |
| --- | --- |
| [`abelian_bf.py`](abelian_bf.py) | Learn a flat Abelian BF state on a square. |
| [`ising_chain.py`](ising_chain.py) | Optimise a transverse-field Ising chain with stochastic reconfiguration. |
| [`linen_ising.py`](linen_ising.py) | Train a custom Flax Linen wavefunction on an open Ising chain. |
| [`manual_training_loop.py`](manual_training_loop.py) | Write a variational Monte Carlo loop with a single trainable stiffness. |

## Penalties, sectors and sampling

| Example | Calculation |
| --- | --- |
| [`gauss_penalty.py`](gauss_penalty.py) | Suppress charge defects on an unrestricted U(1) plaquette. |
| [`target_probability.py`](target_probability.py) | Tune a charge probability with a nonlinear expectation penalty. |
| [`odd_flux_sector.py`](odd_flux_sector.py) | Optimise a state that is odd under reversal of the electric field. |
| [`orthogonal_states.py`](orthogonal_states.py) | Train two low-energy states with an overlap penalty. |
| [`adaptive_importance.py`](adaptive_importance.py) | Track importance sampling during variational energy minimisation. |

## Gauge fields and quantum geometry

| Example | Calculation |
| --- | --- |
| [`three_component_bf.py`](three_component_bf.py) | Learn flatness in three Abelian gauge components on a grid. |
| [`su2_wilson_loops.py`](su2_wilson_loops.py) | Reduce the SU(2) curvature around every triangle of a tetrahedron. |
| [`su2_thiemann.py`](su2_thiemann.py) | Minimise the Euclidean Thiemann constraint on a K5 spin network. |
| [`qr_residual.py`](qr_residual.py) | Train a quantum-reduced state by minimising its squared residual. |

The [driver guide](../../docs/concepts/drivers/running.md) explains how a step draws samples, estimates a gradient and updates parameters. Next, [record a training history](../training_workflows/energy_history.py) or [save the wavefunction](../training_workflows/state_checkpoint.py).

[All neuraLQX examples](../README.md)
