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


"""Measure gauge invariant weight in a product-space wavefunction.

Evaluate the cyclic Gauss equations on the full product basis. Project
by masking disallowed configurations and measure the remaining norm.
Compare it with the fraction of basis states that are physical.
"""

import jax
import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use the full product space for the unprojected network.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Construct the finite Gauss constraint for the same charge interval.
    physical = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=1, auto_constraint=True
    )
    # Use a correlated neural state with no gauge restriction.
    network = nqx.nn.Jastrow(space.size, complex_output=False, rngs=5)
    # Enumerate the three charges on each of four links.
    basis = space.all_states(max_states=81)
    # Evaluate the projection in the product basis.
    allowed = physical.is_valid(basis)
    # Obtain the exact probabilities in the original state.
    weights = jax.nn.softmax(2 * network(basis).real)
    # Compare a uniformly weighted basis with the neural measure.
    print(
        f"Uniform physical weight = {allowed.mean():.5f}   neural physical weight = {weights[allowed].sum():.5f}"
    )

    # Condition on the outcome of the Gauss measurement.
    posterior = weights[allowed] / weights[allowed].sum()
    # Resolve the normalised state into individual flux patterns.
    for pattern, probability in zip(basis[allowed], posterior, strict=True):
        # Report the conditional probability of each physical configuration.
        print(
            f"flux = {pattern.tolist()}   conditional probability = {probability:.5f}"
        )


if __name__ == "__main__":
    main()
