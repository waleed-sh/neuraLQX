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


"""Follow the variational ground state through a coupling sweep.

Increase the cost of electric flux in stages. Keep the wavefunction
between couplings but start a new optimiser at each stage. The measured
second moment shows how the flux distribution narrows.
"""

import optax

import neuralqx as nqx


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # The electric cost of an oriented loop is four times its single-link cost.
    q = model.number(0)
    # Measure the common squared charge throughout the sweep.
    flux_squared = q @ q
    # Use a symmetric quadratic envelope for the circulating flux.
    network = nqx.nn.Jastrow(space.size, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Move from weak to strong electric suppression.
    for coupling in (0.05, 0.15, 0.4, 1.0):
        # Rebuild only the objective at the current coupling.
        energy = curvature + (4 * coupling) * flux_squared
        # Initialise fresh Adam moments for this Hamiltonian.
        driver = nqx.driver.VMC(energy, optax.adam(0.008), variational_state=state)
        # Continue with the parameters learned at the previous coupling.
        driver.run(35, show_progress=False)
        # Resolve the electric and magnetic contributions separately.
        stats = driver.estimate({"flux": flux_squared, "defect": curvature})
        # Read the trend as a finite variational sweep.
        print(
            f"coupling = {coupling:.2f}   <q²> = {stats['flux'].mean.real:.5f}   loop defect = {stats['defect'].mean.real:.5f}"
        )


if __name__ == "__main__":
    main()
