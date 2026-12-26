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


"""Couple a fundamental matrix element to a Peter-Weyl link state.

An open link carries magnetic labels at both endpoints. Starting with
j = 1/2 and m = n = 1/2, inspect the two allowed column spins in a
matrix row of the fundamental holonomy.
"""

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator


def main():
    # Create one directed link between two open endpoints.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Keep both magnetic indices explicitly through spin one.
    space = nqx.hilbert.SU2PeterWeylHilbert(graph, two_j_max=2)
    # Encode the bra using doubled spin and magnetic labels.
    row = space.encode(two_j=jnp.array([1]), two_m=jnp.array([1]), two_n=jnp.array([1]))
    # Choose the upper-left fundamental matrix component.
    operator = EdgeHolonomyOperator(space, edge=0, two_a=1, two_b=1)
    # Resolve its Clebsch-Gordan branches.
    columns, elements = operator.get_conn_padded(row)

    # Omit any padding slots with zero coefficient.
    for column, value in zip(
        columns[elements != 0], elements[elements != 0], strict=True
    ):
        # Convert the packed state back to the three link labels.
        two_j, two_m, two_n = space.decode(column)
        # Express both endpoint labels in ordinary spin units.
        print(
            f"j = {two_j[0] / 2:g}   m = {two_m[0] / 2:g}   n = {two_n[0] / 2:g}   element = {value:.5f}"
        )


if __name__ == "__main__":
    main()
