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

# Parallel simulations

Use the [CPU setup guide](../../docs/distributed/cpu.md) or install this checkout as described in the [examples index](../README.md). Each script configures logical CPU devices in a single process before JAX starts. Launch the scripts separately from a terminal so that each can choose its own mesh.

From the repository root, run

```sh
python examples_GH/parallelism/sample_sharding.py
```

The first three scripts use four logical devices. The hybrid run uses eight, with two positions along each of three axes. Tensor partners process the same samples. Count each global draw once when interpreting the reported uncertainty. These examples demonstrate how work is placed on devices sharing one CPU host.

| Example | Calculation |
| --- | --- |
| [`sample_sharding.py`](sample_sharding.py) | Distribute Markov chains across four logical CPU devices. |
| [`operator_sharding.py`](operator_sharding.py) | Distribute a sum of plaquette defects over logical CPU devices. |
| [`tensor_parallel_mlp.py`](tensor_parallel_mlp.py) | Split a neural charge wavefunction across pairs of CPU workers. |
| [`hybrid_vmc.py`](hybrid_vmc.py) | Optimise a charge network on a two-by-two-by-two logical CPU mesh. |

The [sharding guide](../../docs/distributed/sharding.md) explains the axes in more detail. For hardware setup, see [multiple GPUs](../../docs/distributed/multi-gpu.md) and [multiple hosts](../../docs/distributed/multi-node.md).

[All neuraLQX examples](../README.md)
