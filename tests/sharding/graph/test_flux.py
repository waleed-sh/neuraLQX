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


"""Graph incidence and cycle orientation on differently ordered device meshes."""

import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.graph import Graph
from neuralqx.hilbert import U1GaugeInvariantHilbert
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize(
    "graph_kind", ["triangle", "parallel", "self-loop-bridge", "two-cycles"]
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.installed_wheel
def test_batch_charge_agrees_with_oriented_incidence_on_every_device(
    graph_kind, reverse
):
    a, b, c, d, e = [(i, i % 2, 0) for i in range(5)]
    links = {
        "triangle": [(a, b), (c, b), (c, a)],
        "parallel": [(a, b), (b, a), (a, b)],
        "self-loop-bridge": [(a, a), (a, b)],
        "two-cycles": [(a, b), (b, a), (b, d), (d, e), (e, b)],
    }[graph_kind]
    graph = Graph(links, is_planar=True)
    # Count both ends of a self-loop. They cancel even on a component with an attached bridge.
    incidence = np.array(
        [
            [int(src == v) - int(dst == v) for src, dst in links]
            for v in dict.fromkeys(v for pair in links for v in pair)
        ]
    )
    space = U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    q = np.random.default_rng(11).integers(
        -2, 3, (jax.device_count() * 48, len(links)), dtype=np.int32
    )
    q[::5] = 0
    mask = np.all((q @ incidence.T) % 5 == 0, axis=1)
    mesh = work_mesh(reverse)
    placed = place(q, mesh, "chains", None)
    valid = jax.jit(space.is_valid, out_shardings=NamedSharding(mesh, P("chains")))(
        placed
    )
    check_slices(valid, mask, partitions=jax.device_count())
    # A graph circuit must preserve every vertex charge before taking residues.
    for loop in graph.dressed_minimal_loops():
        shift = np.zeros(len(links), np.int32)
        for edge, action in loop.dressed_edges:
            shift[graph.edge_to_index(edge)] += (
                1 if action["type"] == "creation" else -1
            )
        np.testing.assert_array_equal(incidence @ shift, 0)
        shifted = ((q + shift + 2) % 5) - 2
        moved = jax.jit(space.is_valid, out_shardings=valid.sharding)(
            place(shifted, mesh, "chains", None)
        )
        check_slices(moved, mask, partitions=jax.device_count())
