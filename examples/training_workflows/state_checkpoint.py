# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Save a trained wavefunction and resume measurements.

A variational state checkpoint carries the parameters and Markov chains.
The saved state can measure a new observable without retraining. A new
driver would start with fresh optimiser history.
"""

from pathlib import Path
from tempfile import mkdtemp

import optax

import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Optimise the loop constraint before saving the parameterised state.
    driver = nqx.driver.VMC(curvature, optax.adam(0.01), variational_state=state)
    # Accept sixty updates with the current optimiser.
    driver.run(60, show_progress=False)

    # Give each launch a separate persistent directory in the working directory.
    directory = Path(mkdtemp(prefix="bf_run_", dir="."))
    # Record the training step as an annotation for later reference.
    path = state.save(
        directory / "wavefunction.nqx",
        metadata={"updates": driver.step_count},
    )
    # Reconstruct the built-in network, Hilbert space and sampler from disk.
    restored = nqx.vqs.VariationalState.from_file(path)
    # Increase only the measurement budget of the restored state.
    restored.n_samples = 4096
    # Choose an electric observable that was absent from the objective.
    charge = nqx.lqx.LqxWCL1D(restored.hilbert).number(0)
    # Draw new configurations from the saved chain endpoints.
    result = restored.expect(charge @ charge)
    # Show the measurement and the reusable file location.
    print(f"Restored <q²> = {result.mean.real:.5f} ± {result.error_of_mean:.5f}")
    # Resolve the directory so the checkpoint is easy to find.
    print(f"Saved wavefunction in {path.resolve()}")


if __name__ == "__main__":
    main()
