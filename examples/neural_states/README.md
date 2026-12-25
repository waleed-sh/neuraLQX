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

# Neural wavefunctions

Start with a Gaussian on one link. Varying its phase changes a holonomy expectation while keeping the charge probabilities fixed. The same distinction between phase and magnitude matters when a complex neural wavefunction is used in place of the Gaussian.

From the repository root, run

```sh
python examples_GH/neural_states/analytic_flux_packet.py
```

For a comparison of architectures, the [convolutional example](convolutional_structure_factor.py) learns staggered order on a ring. The [graph network](graph_network_strings.py) learns a preference for two occupied links that meet at a vertex. The [autoregressive fit](autoregressive_ising_fit.py) generates fresh spin strings and measures their density of domain walls.

## Amplitudes, phases and correlations

| Example | Calculation |
| --- | --- |
| [`analytic_flux_packet.py`](analytic_flux_packet.py) | Wrap a complex Gaussian flux packet as a variational state. |
| [`jastrow_order.py`](jastrow_order.py) | Tune a Jastrow wavefunction from staggered to aligned spins. |
| [`rbm_renyi_entropy.py`](rbm_renyi_entropy.py) | Measure the second Rényi entropy of a complex RBM state. |
| [`wavefunction_phase.py`](wavefunction_phase.py) | Measure the effect of a neural phase on a loop expectation. |
| [`custom_even_network.py`](custom_even_network.py) | Build a charge-reversal invariant network with Flax NNX. |

## Lattice networks and direct sampling

| Example | Calculation |
| --- | --- |
| [`convolutional_structure_factor.py`](convolutional_structure_factor.py) | Resolve the static structure factor of a periodic convolutional state. |
| [`graph_network_strings.py`](graph_network_strings.py) | Compare two-link strings with and without a common endpoint. |
| [`autoregressive_marginals.py`](autoregressive_marginals.py) | Sample link occupations directly from a recurrent neural wavefunction. |
| [`autoregressive_ising_fit.py`](autoregressive_ising_fit.py) | Fit a directly sampleable wavefunction to a classical Ising distribution. |

Use the [network guide](../../docs/concepts/networks/index.md) to choose an architecture or follow the [custom model guide](../../docs/concepts/networks/custom-models.md) to bring your own. The [Linen example](../variational_monte_carlo/linen_ising.py) takes a custom model through a complete optimisation.

[All neuraLQX examples](../README.md)
