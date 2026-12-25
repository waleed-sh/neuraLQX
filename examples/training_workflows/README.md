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

# Training workflows

Start by recording the total energy and its electric contribution during a plaquette optimisation. Open `energy_history.png` to see the two series and the shaded uncertainty of the total energy. The corresponding records are saved in `energy_history.json`. A new run replaces both files.

From the repository root, run

```sh
python examples_GH/training_workflows/energy_history.py
```

The energy trace describes samples drawn before each recorded update. A state saved after an update has different parameters. For a measurement of that state, draw a fresh batch as in [state_checkpoint.py](state_checkpoint.py). Its checkpoint stays in a new `bf_run_*` directory.

| Example | Calculation |
| --- | --- |
| [`energy_history.py`](energy_history.py) | Plot the approach to a variational energy minimum. |
| [`measurement_callback.py`](measurement_callback.py) | Measure an expensive observable less often than the loss. |
| [`early_stopping.py`](early_stopping.py) | Stop a BF calculation after several small residuals. |
| [`coupling_sweep.py`](coupling_sweep.py) | Follow the variational ground state through a coupling sweep. |
| [`cutoff_transfer.py`](cutoff_transfer.py) | Continue a variational calculation at a higher charge cutoff. |
| [`state_checkpoint.py`](state_checkpoint.py) | Save a trained wavefunction and resume measurements. |

Read [monitoring a run](../../docs/concepts/drivers/monitoring.md) for the timing of measurements and [transferring weights](../../docs/concepts/vqs/transfer.md) for changes of physical space. The [utilities examples](../utils/README.md) cover periodic snapshots, fresh chains and optimiser history.

[All neuraLQX examples](../README.md)
