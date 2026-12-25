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


"""Reconstruct a two-plaquette charge network from its free links.

With three values per link and two independent cycles, nine choices of
free flux determine all seven link labels. Watch how the shared edge
responds when the two circulations reinforce or cancel each other."""

from itertools import product

import jax.numpy as jnp

import neuralqx as nqx


def main():
    # Build a strip of two adjacent square plaquettes.
    graph = nqx.graph.Grid2D(2, 3)
    # Solve the finite cyclic Gauss relations on a spanning forest.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=1, auto_constraint=True)

    # Read the independent link indices chosen by the solver.
    free = jnp.array(space.topology.free)
    # Enumerate all assignments of the free charges.
    choices = jnp.array(list(product((-1, 0, 1), repeat=len(free))), dtype=space.dtype)
    # Insert the assignments into otherwise empty charge networks.
    seeds = (
        jnp.zeros((len(choices), space.size), dtype=space.dtype)
        .at[:, free]
        .set(choices)
    )
    # Reconstruct the dependent charges in the order required by Gauss law.
    networks = space.reimpose_gauge_fixing(seeds)

    # Locate the common link by its geometric endpoints.
    middle = graph.edge_to_index(((0, 1, 0), (1, 1, 0)))
    # Identify the input and output columns in the table.
    print(f"Free links {free.tolist()}   shared link {middle}   complete network")
    # Compare the shared charge across the entire gauge invariant basis.
    for pair, network in zip(choices.tolist(), networks.tolist(), strict=True):
        # Keep each row in the graph's edge order.
        print(f"{str(pair):18} {network[middle]:4d}          {network}")


if __name__ == "__main__":
    main()
