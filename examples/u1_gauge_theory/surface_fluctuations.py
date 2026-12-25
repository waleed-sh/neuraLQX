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


"""Measure correlations between overlapping surfaces on a spatial graph.

Use a uniform sample of cyclic gauge invariant charge networks. The two
surface areas share a puncture, which drops out of their difference.
Compute the root mean square difference and the area correlation.
"""

import numpy as np

import jax
import neuralqx as nqx


def main():
    # Create a spatial K5 graph with four links at each vertex.
    graph = nqx.graph.K5Graph()
    # Impose the cyclic Gauss equations in each of the three components.
    space = nqx.hilbert.U1GaugeInvariantHilbert(
        graph, cutoff=2, gauge_dimensions=3, auto_constraint=True
    )
    # Select the 3+1 weak coupling model.
    model = nqx.lqx.LqxWCL4D(space)
    # Specify two surfaces through their puncturing edges.
    left, right = graph.edges[:2], graph.edges[1:3]
    # Use the same charge networks for all three observables.
    samples = space.random_state(jax.random.key(42), size=2048)

    # Evaluate each diagonal operator on the full batch.
    def values(operator):
        # Sum the row contributions over the connection axis.
        _, elements = operator.get_conn_padded(samples)
        # Move the diagonal eigenvalues to NumPy for statistics.
        return np.asarray(elements).sum(axis=-1)

    # Obtain the two area samples separately.
    area_left = values(model.get_area(left))
    # The first puncture on the right also belongs to the left surface.
    area_right = values(model.get_area(right))
    # Measure the squared difference as a single observable.
    delta_squared = values(model.area_difference_squared_surfaces((left, right)))

    # Quantify the common fluctuations in dimensionless flux units.
    print(f"Area correlation = {np.corrcoef(area_left, area_right)[0, 1]:.4f}")
    # Taking the square root after averaging retains the fluctuations.
    print(f"RMS area difference = {np.sqrt(delta_squared.mean()):.4f}")


if __name__ == "__main__":
    main()
