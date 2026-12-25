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

# Measurements and gradients

The first calculation groups local energy estimates by the magnitude of the circulation. Compare the local energy of each group with its probability. A rare configuration can contribute appreciably to the mean and even more to the variance.

From the repository root, run

```sh
python examples_GH/measurements/local_energy_distribution.py
```

Two estimators can have the same expectation and different variances. In [squared_estimators.py](squared_estimators.py), the wavefunction has full support and both estimators use the same configurations. This lets you compare their fluctuations directly.

## Statistics and observables

| Example | Calculation |
| --- | --- |
| [`local_energy_distribution.py`](local_energy_distribution.py) | Locate large local energies in a trial state. |
| [`connected_charge.py`](connected_charge.py) | Measure connected probabilities on a charge network. |
| [`correlated_uncertainty.py`](correlated_uncertainty.py) | Estimate how autocorrelation affects the error on a flux measurement. |
| [`streamed_su2_area.py`](streamed_su2_area.py) | Accumulate an SU(2) area estimate without storing entire trajectories. |

## Response and gradients

| Example | Calculation |
| --- | --- |
| [`flux_response.py`](flux_response.py) | Differentiate a flux polarisation with respect to a bias. |
| [`batched_ising_gradient.py`](batched_ising_gradient.py) | Evaluate a many-spin energy gradient in small batches. |

## Squared actions and restricted spaces

| Example | Calculation |
| --- | --- |
| [`squared_estimators.py`](squared_estimators.py) | Compare two Monte Carlo estimators of the same squared residual. |
| [`outgoing_residual.py`](outgoing_residual.py) | Estimate how much of a residual lies beyond the variational cutoff. |

See [expectations and gradients](../../docs/concepts/vqs/expectations.md) for the sampling conventions. The [squared estimators guide](../../docs/concepts/operators/squared-estimators.md) discusses what changes when a wavefunction vanishes on part of the basis.

[All neuraLQX examples](../README.md)
