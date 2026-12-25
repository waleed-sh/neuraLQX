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

# Optimisation

An additive shift of all log amplitudes rescales a wavefunction and disappears on normalisation. The first calculation finds this redundant parameter as a zero mode of the quantum geometric tensor. The next one uses that tensor to control how far the physical state moves.

From the repository root, run

```sh
python examples_GH/optimisation/metric_zero_mode.py
```

For a larger parameter count, compare the small dense calculation in [spectral_regularisation.py](spectral_regularisation.py) with [matrix_free_sr.py](matrix_free_sr.py). The latter applies the metric to vectors inside a conjugate gradient solve.

| Example | Calculation |
| --- | --- |
| [`metric_zero_mode.py`](metric_zero_mode.py) | Identify the normalisation direction of the quantum geometric tensor. |
| [`metric_step_length.py`](metric_step_length.py) | Choose a step size from a target distance between quantum states. |
| [`spectral_regularisation.py`](spectral_regularisation.py) | Resolve the effect of small metric eigenvalues on an SR direction. |
| [`matrix_free_sr.py`](matrix_free_sr.py) | Optimise an Ising wavefunction with matrix-free natural gradients. |
| [`coordinated_schedules.py`](coordinated_schedules.py) | Decay the learning rate and the SR shift on separate schedules. |
| [`frozen_phase.py`](frozen_phase.py) | Optimise a flux envelope while holding its phase gradient fixed. |

See the [quantum geometric tensor](../../docs/concepts/optimisers/qgt.md) and [stochastic reconfiguration](../../docs/concepts/optimisers/sr.md) guides for the metric and regularisation conventions. The [Ising optimisation](../variational_monte_carlo/ising_chain.py) also evaluates the final state exactly.

[All neuraLQX examples](../README.md)
