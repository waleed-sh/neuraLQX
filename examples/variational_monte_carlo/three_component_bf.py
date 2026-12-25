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


"""Learn flatness in three Abelian gauge components on a grid.

The planar weak coupling model sums the curvature over three internal
directions. Measure the volume at the shared vertex after training
against the mean loop defect.
"""

import optax

import neuralqx as nqx


def main():
    # Create four square plaquettes around a central four-valent vertex.
    graph = nqx.graph.Grid2D(3, 3)
    # Enforce the cyclic Gauss relations independently in the three copies.
    space = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=3, auto_constraint=True
    )
    # Select the planar U(1)³ weak coupling model.
    model = nqx.lqx.LqxWCL3D(space)
    # Average the summed component defects over the four faces.
    curvature = model.get_curvature_constraint(normalize=True)

    # Represent the log amplitude by a real two-layer network.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="tanh",
        complex_output=False,
        rngs=7,
    )
    # Propose local changes among the free cycle variables.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=6)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )
    # Optimise the curvature alone so volume remains an independent observable.
    driver = nqx.driver.VMC(
        curvature, optax.adam(0.008), variational_state=state, loss_name="Curvature"
    )
    # Allow the amplitudes to relax towards flatness.
    driver.run(40, show_progress=False)

    # Measure the volume at the shared central vertex.
    centre = next(v for v in graph.vertices if graph.valence(v) == 4)
    # Read the planar volume at this intersection.
    volume = model.get_volume(centre)
    # Draw a larger sample after the last update.
    state.n_samples = 2048
    # Evaluate geometry and curvature on the same batch.
    results = driver.estimate({"Curvature": curvature, "Volume": volume})
    # Show both uncertainties to distinguish the two physical quantities.
    for name, stats in results.items():
        # Report the mean with its estimated sampling error.
        print(f"{name} = {stats.mean.real:.5f} ± {stats.error_of_mean:.5f}")


if __name__ == "__main__":
    main()
