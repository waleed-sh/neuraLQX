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


"""Condition an SU(2) area distribution on a nonempty spin network.

The vacuum projector removes the globally empty configuration. Other
networks can still have zero area on a selected surface because their
nonzero spins lie elsewhere.
"""

import jax
import neuralqx as nqx


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Enumerate the spin network basis through spin one half.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1, exact=True)
    # Use the same amplitudes before and after removing the vacuum.
    network = nqx.nn.MLP(space.size, hidden_features=(12,), rngs=4)
    # Set the log amplitude of the all-zero configuration to minus infinity.
    conditioned = nqx.nn.projectors.nonvacuum(network)
    # Enclose the first vertex by a surface.
    area = nqx.lqx.LqxSU2(space).get_area(graph.edges_at(graph.vertices[0]))
    # Use the entire gauge invariant basis for exact probabilities.
    basis = space.all_states(max_states=1000)
    # Obtain the surface area of each basis state.
    _, elements = area.get_conn_padded(basis)
    # Identify states without any puncture carrying nonzero spin.
    empty_surface = elements.sum(axis=-1) == 0

    # Renormalise each wavefunction separately.
    for label, model in [("all states", network), ("nonvacuum", conditioned)]:
        # Sum probabilities over every configuration with zero area.
        probabilities = jax.nn.softmax(2 * model(basis).real)
        # Compare zero-area weight with and without the global vacuum.
        print(f"{label:10}   P(area = 0) = {probabilities[empty_surface].sum():.6f}")


if __name__ == "__main__":
    main()
