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

# neuraLQX examples

> [!WARNING]
> These examples were generated with **OpenAI Codex (GPT-6)** and checked by the neuraLQX developers.

Choose a calculation from the 120 standalone Python scripts below. Each one builds its own system, explains the steps in the source and produces a measurement, a figure or a saved result. You can run any script without running another example first.

## Run a first calculation

From the repository root, use a Python 3.11 or newer environment. To run the examples against this checkout, install the checkout into that environment. The [installation guide](../docs/start/installation.md) covers the released package and links to the hardware guides.

```sh
# Install the library from this checkout.
python -m pip install -e .

# Solve the square plaquette in the gauge invariant basis.
python examples_GH/u1_gauge_theory/bf_ground_state.py

# Learn the same distribution by variational Monte Carlo.
python examples_GH/variational_monte_carlo/abelian_bf.py
```

The [exact calculation](u1_gauge_theory/bf_ground_state.py) gives five equally likely circulations. The [variational calculation](variational_monte_carlo/abelian_bf.py) reports how the curvature changes during training and estimates each probability from samples. Look for values near 0.2. The two scripts orient their links differently, so the signs of individual link labels can differ around the same loop.

For a guided introduction to SU(2), follow the [quick start](../docs/start/quickstart.md) or the [first simulation notebook](../docs/tutorials/notebooks/first-simulation.ipynb).

## Choose a topic

### Building a system

| Topic | Scripts | What you can do |
| --- | ---: | --- |
| [Graphs and embeddings](graphs/README.md) | 5 | Orient a loop, identify winding cycles and inspect a dual graph. |
| [Hilbert spaces and constraints](hilbert_spaces/README.md) | 5 | Count valid states, reconstruct charges and study cutoff effects. |
| [Symbolic operators](symbolic_operators/README.md) | 7 | Assemble matrix elements, local updates and lattice Hamiltonians. |

### Physical models

| Topic | Scripts | What you can do |
| --- | ---: | --- |
| [Quantum many-body systems](many_body/README.md) | 8 | Calculate entanglement, transport and spectra in spin and particle models. |
| [U(1) gauge theory](u1_gauge_theory/README.md) | 8 | Follow a flux quench, study flatness and measure spatial geometry. |
| [SU(2) spin networks](su2_spin_networks/README.md) | 10 | Resolve intertwiner multiplicities, geometric spectra and constraint kernels. |
| [Reduced gravity](reduced_gravity/README.md) | 5 | Study bounded shifts, radial geometry and the Hamilton constraint. |

### Wavefunctions and measurements

| Topic | Scripts | What you can do |
| --- | ---: | --- |
| [Neural wavefunctions](neural_states/README.md) | 9 | Build analytic, convolutional, graph and autoregressive states. |
| [Symmetries and projections](symmetry/README.md) | 5 | Select momentum, parity, blockade and gauge sectors. |
| [Sampling](sampling/README.md) | 9 | Choose proposals, reweight rare events and follow chain motion. |
| [Measurements and gradients](measurements/README.md) | 8 | Estimate uncertainties, connected correlations and squared residuals. |

### Training and running simulations

| Topic | Scripts | What you can do |
| --- | ---: | --- |
| [Variational Monte Carlo](variational_monte_carlo/README.md) | 13 | Train spin and gauge states, impose penalties and target excited states. |
| [Optimisation](optimisation/README.md) | 6 | Study the quantum geometric tensor and stochastic reconfiguration. |
| [Training workflows](training_workflows/README.md) | 6 | Log measurements, stop a run and transfer weights across cutoffs. |
| [Saving, loading and utilities](utils/README.md) | 12 | Inspect checkpoints, resume Adam and export data to CSV and NumPy. |
| [Parallel simulations](parallelism/README.md) | 4 | Partition chains, operator terms and network layers on one CPU host. |

## Follow a calculation across topics

**Spin chains.** Start with [exact Ising correlations](many_body/ising_correlations.py), then [optimise the six-spin chain](variational_monte_carlo/ising_chain.py). Compare its sampled energy with the full-basis expectation of the trained state and the exact ground energy. The [CSV export](utils/energy_csv.py) records a training trace in units of energy per spin.

**Quantum geometry.** Count [intertwiner assignments on K5](su2_spin_networks/intertwiner_multiplicities.py), find the [area spectrum](su2_spin_networks/area_spectrum.py) and study [volume in one intertwiner block](su2_spin_networks/vertex_volume_spectrum.py). The [Euclidean constraint example](variational_monte_carlo/su2_thiemann.py) measures the area of a surface after a short optimisation.

**Returning to a saved run.** [Train and save a state](training_workflows/state_checkpoint.py), [inspect its metadata](utils/inspect_checkpoint.py) and [recover its flux probabilities](utils/measure_checkpoint.py). The [utilities guide](utils/README.md) shows how to pass the same checkpoint to a new Python process and which files to keep for a training restart.

## Reading the results

The small bases and short runs keep the calculations practical on a CPU. JAX can spend much of a first run compiling. Launch each example in its own Python process, especially the parallel examples, which configure logical CPU devices before importing JAX.

When adapting a script, check the basis size before increasing a cutoff or building a dense matrix. For Monte Carlo estimates, the reported sampling error describes a fixed state. Assess [chain mixing](../docs/concepts/samplers/diagnostics.md), repeat with different seeds and vary the training budget before drawing conclusions about convergence.

### Files written by the examples

Outputs go to the directory where you launch Python. [Dual graph plotting](graphs/edge_neighbours.py) writes `edge_neighbours.png`, [radial geometry](reduced_gravity/radial_geometry.py) writes `radial_geometry.png`, and [energy history](training_workflows/energy_history.py) writes `energy_history.png` and `energy_history.json`. Rerunning these scripts replaces those files.

Persistent checkpoints and the CSV and NumPy exports use new directories on each run and print their paths. Short save and load demonstrations use temporary directories that are removed when the example finishes.
