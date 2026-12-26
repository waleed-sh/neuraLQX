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


"""Export an Ising energy trace with sampling uncertainties to CSV.

Log every third measurement and keep the original step numbers. The
CSV pairs each pre-update energy with the standard error estimated
from the same Monte Carlo batch.
"""

import csv
from pathlib import Path
from tempfile import mkdtemp

import optax

import neuralqx as nqx
from neuralqx.operator import symbolic as s
from neuralqx.utils.io.logging import RuntimeLogger


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Use Pauli Z eigenvalues for the spin on each edge.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((-1, 1))
    )
    # Couple nearest neighbours ferromagnetically along the open chain.
    bonds = [(i, i + 1) for i in range(space.size - 1)]
    # Use unit coupling and a unit transverse field.
    hamiltonian = (
        s.SymbolicOperatorBuilder(space, "ising", hermitian=True)
        .for_each(("i", "j"), over=bonds)
        .emit(matrix_element=-s.site("i").value * s.site("j").value)
        .for_each_site("i")
        .emit(s.affine("i", scale=-1, bias=0), matrix_element=-1)
        .compile(deduplicate_connected_components=False)
    )
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Retain one record every three updates.
    history = RuntimeLogger(every=3)
    # Assign a stable name to the energy series.
    driver = nqx.driver.VMC(
        hamiltonian, optax.adam(0.02), variational_state=state, loss_name="Energy"
    )
    # Store the measurements in the logger alone.
    driver.run(60, logger=history, store_history=False, show_progress=False)

    # Extract the original step indices with the total energy.
    steps, means = history["Energy"]["Mean"].as_arrays()
    # Read the matching standard errors of the measured means.
    _, errors = history["Energy"]["Sigma"].as_arrays()
    # Start a separate output directory for each run.
    directory = Path(mkdtemp(prefix="ising_", dir="."))
    # Use a portable text file for plotting in other tools.
    path = directory / "energy.csv"
    # Disable newline translation so the CSV writer controls row endings.
    with path.open("w", encoding="utf-8", newline="") as stream:
        # Let the CSV writer quote each field and terminate each row.
        writer = csv.writer(stream)
        # Separate the central value from its sampling uncertainty.
        writer.writerow(["step", "energy_per_site", "standard_error_per_site"])
        # Preserve the pairing of the measurements and their step labels.
        for step, mean, error in zip(steps, means, errors, strict=True):
            # Convert the total energy and error to units per spin.
            writer.writerow([step, mean.real / space.size, error / space.size])

    # Report the last logged estimate using the same units as the file.
    print(
        f"Step {steps[-1]}    E/N = {means[-1].real / space.size:.5f} ± {errors[-1] / space.size:.5f}"
    )
    # Locate the full trace for later plotting.
    print(f"Saved energy history in {path.resolve()}")


if __name__ == "__main__":
    main()
