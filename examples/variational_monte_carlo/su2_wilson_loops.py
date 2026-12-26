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


"""Reduce the SU(2) curvature around every triangle of a tetrahedron.

Use a trivalent graph so the edge spins specify the invariant basis.
After training, resolve the mean loop defect into individual fundamental
Wilson loop expectations.
"""

from itertools import combinations

import optax

import neuralqx as nqx


def main():
    # Label four vertices of a tetrahedron in Cartesian coordinates.
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    # Join every pair to form its six spatial links.
    graph = nqx.graph.Graph(list(combinations(vertices, 2)), is_planar=False)
    # Keep edges in the trivial or fundamental representation.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1, exact=True)
    # Use the fixed graph holonomies of the SU(2) model.
    model = nqx.lqx.LqxSU2(space)
    # Average the fundamental loop defect I - W/2 over the four faces.
    curvature = model.get_curvature_constraint(normalize=True)
    # At a trivalent vertex there are no independent channel changes.
    sampler = nqx.sampler.MetropolisSU2(
        space, weights=(0.8, 0.0, 0.0, 0.2), n_chains=8, sweep_size=4
    )
    # Give the wavefunction independent log-magnitude and phase outputs.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(8, 8),
        activation="tanh",
        complex_output=True,
        rngs=7,
    )
    # Use a fresh sampling seed and discard the initial sweeps.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=256, n_discard_per_chain=16, sampler_seed=11
    )
    # Optimise the mean defect before resolving the faces.
    driver = nqx.driver.VMC(curvature, optax.adam(0.01), variational_state=state)
    # Use a short training horizon for the small basis.
    driver.run(30, show_progress=False)

    # Gather a larger common measurement batch.
    state.n_samples = 2048
    # Inspect each loop individually to resolve spatial differences.
    for i, face in enumerate(graph.dressed_minimal_loops()):
        # Measure the fundamental trace without the factor of one half.
        result = state.expect(model.get_holonomy(face))
        # Keep the label of the face and the uncertainty.
        print(
            f"face = {i}   Wilson trace = {result.mean.real:.5f} ± {result.error_of_mean:.5f}"
        )


if __name__ == "__main__":
    main()
