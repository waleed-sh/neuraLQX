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

# Saving, loading and utilities

Start with a small rotor. With no arguments, the example trains a wavefunction, saves it in a new `rotor_*` directory, reloads it and prints the probabilities of the five allowed circulations. Every script in this folder can run on its own.

From the repository root, run

```sh
python examples_GH/utils/measure_checkpoint.py
```

## Reuse a checkpoint

Copy the absolute path printed by the first command into the shell variable below. The first script reads the manifest. The second reconstructs the state and evaluates the distribution from its saved parameters. Supplying a path skips training.

```sh
# Replace this value with the printed path to your run.
checkpoint="/path/to/rotor.nqx"

# Read the software versions, annotations and array counts.
python examples_GH/utils/inspect_checkpoint.py "$checkpoint"

# Recover the flux probabilities in another process.
python examples_GH/utils/measure_checkpoint.py "$checkpoint"
```

The same commands accept the one-plaquette state saved by [state_checkpoint.py](../training_workflows/state_checkpoint.py) or [periodic_checkpoints.py](periodic_checkpoints.py). The inspection script also accepts measurement archives. The flux calculation assumes a single U(1) plaquette with one independent charge.

## Decide what to keep

For a new measurement, keep the variational state checkpoint. It stores the model variables, sampler settings, chain endpoints and random streams. Including a cached batch lets you revisit the same configurations. Advance the chains before counting another block of samples.

For a training restart, save the optimiser state and update count at the same point as the wavefunction. [resume_adam.py](resume_adam.py) writes `wavefunction.nqx` and `adam.nqx` together after 15 updates. Keep the pair in the same directory. With no arguments the script reopens both files and completes the 40 updates in one invocation.

To pause and resume in separate processes, use the directory printed after the first command.

```sh
# Pause at update 15 and leave both files on disk.
python examples_GH/utils/resume_adam.py --save-only

# Supply the printed directory to finish the remaining 25 updates.
python examples_GH/utils/resume_adam.py --resume "/path/to/adam_directory"
```

The scripts that retain files print their locations. Each launch creates a separate directory for its output. The remaining examples use temporary files or work entirely in memory.

## State checkpoints

| Example | Calculation |
| --- | --- |
| [`measure_checkpoint.py`](measure_checkpoint.py) | Measure the circulation distribution in a saved plaquette state. |
| [`inspect_checkpoint.py`](inspect_checkpoint.py) | Read a checkpoint's provenance and array inventory before loading it. |
| [`periodic_checkpoints.py`](periodic_checkpoints.py) | Save a sequence of wavefunctions during training. |

## Sampling and training restarts

| Example | Calculation |
| --- | --- |
| [`continue_chains.py`](continue_chains.py) | Pool flux measurements from both sides of a sampling checkpoint. |
| [`restart_sampler.py`](restart_sampler.py) | Start fresh Markov chains around an existing wavefunction. |
| [`custom_model_checkpoint.py`](custom_model_checkpoint.py) | Recover a custom Linen wavefunction by supplying its architecture. |
| [`resume_adam.py`](resume_adam.py) | Resume a manual optimisation loop with its Adam moments and step count. |

## Measurement archives and exports

| Example | Calculation |
| --- | --- |
| [`save_measurements.py`](save_measurements.py) | Store several flux observables as one measurement archive. |
| [`load_subtree.py`](load_subtree.py) | Load an area spectrum without reading the full spin network basis. |
| [`export_wavefunction.py`](export_wavefunction.py) | Export complex amplitudes with their charge configurations to NumPy. |
| [`energy_csv.py`](energy_csv.py) | Export an Ising energy trace with sampling uncertainties to CSV. |

## Random streams

| Example | Calculation |
| --- | --- |
| [`random_streams.py`](random_streams.py) | Split one seed into independent repeats of a flux measurement. |

The [state persistence guide](../../docs/concepts/vqs/saving.md) explains compatibility and sampling modes. Read [checkpointing during training](../../docs/concepts/drivers/checkpointing.md) for the order of callbacks and updates. To keep a plot and a JSON log as well, run [the energy history example](../training_workflows/energy_history.py).

[All neuraLQX examples](../README.md)
