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

# Sampling

Start with a discrete Gaussian whose probability decreases with the square of the charge. The first example separates equilibration from measurement and passes the final chain state of each stage to the next.

From the repository root, run

```sh
python examples_GH/sampling/charge_histogram.py
```

A frequently accepted proposal can still move a chain very little. Compare the squared jump distance in [proposal_distances.py](proposal_distances.py) with the correlation between successive draws in [sweep_autocorrelation.py](sweep_autocorrelation.py). When changing the sampling distribution, keep the weights with the samples.

## Proposals and equilibration

| Example | Calculation |
| --- | --- |
| [`charge_histogram.py`](charge_histogram.py) | Sample a discrete Gaussian with the low-level Metropolis interface. |
| [`proposal_distances.py`](proposal_distances.py) | Compare long and short proposals for the same flux distribution. |
| [`sweep_autocorrelation.py`](sweep_autocorrelation.py) | Measure the memory of an electric flux along a Markov chain. |

## Moves for constrained systems and collective modes

| Example | Calculation |
| --- | --- |
| [`collective_spin_flips.py`](collective_spin_flips.py) | Mix a global spin reversal into local Ising proposals. |
| [`fixed_number_exchange.py`](fixed_number_exchange.py) | Sample a trapped three-particle gas with exchange moves. |
| [`gauge_flux_correlations.py`](gauge_flux_correlations.py) | Measure correlations between neighbouring plaquettes. |
| [`su2_chain_motion.py`](su2_chain_motion.py) | Distinguish changes of edge spins from recoupling moves on K5. |

## Alternative sampling distributions

| Example | Calculation |
| --- | --- |
| [`importance_weights.py`](importance_weights.py) | Recover a rare charge probability from a broader sampling distribution. |
| [`operator_blur.py`](operator_blur.py) | Sample configurations reached by a flux-changing residual. |

Read the [sampler diagnostics](../../docs/concepts/samplers/diagnostics.md) before choosing a sweep size. The [importance sampling notebook](../../docs/tutorials/notebooks/importance-sampling.ipynb) develops the connection between proposal density, weights and expectations.

[All neuraLQX examples](../README.md)
