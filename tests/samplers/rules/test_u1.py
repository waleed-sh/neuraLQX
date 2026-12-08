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


"""U(1) proposal probabilities on the kernel of the oriented incidence matrix."""

from itertools import combinations
from itertools import product
from math import comb

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.sampler import MetropolisSampler
from neuralqx.sampler import MetropolisU1Gauge
from neuralqx.sampler import U1GaugeRule

from ..reference import check_kernel
from ..reference import levels

A, B, C = (0, 0, 0), (1, 0, 0), (0, 1, 0)
GRAPHS = {
    "bridge": [(A, B)],
    "loop-and-bridge": [(A, A), (A, B)],
    "reversed-triangle": [(A, B), (C, B), (C, A)],
    "two-loops": [(A, A), (A, B), (B, B)],
}


@pytest.mark.installed_wheel
@pytest.mark.parametrize(
    "name,copies,draws",
    [
        ("bridge", 1, 1),
        ("reversed-triangle", 1, 1),
        ("reversed-triangle", 2, 1),
        ("reversed-triangle", 2, 2),
        ("loop-and-bridge", 1, 1),
        ("two-loops", 1, 1),
        ("two-loops", 1, 2),
    ],
)
@pytest.mark.parametrize("adjacent", [False, True])
def test_gauge_move_has_exact_modular_flux_kernel(name, copies, draws, adjacent):
    graph = Graph(GRAPHS[name], is_planar=True)
    space = U1GaugeInvariantHilbert(
        graph, cutoff=1, gauge_dimensions=copies, auto_constraint=True
    )
    incidence = np.array(
        [
            [int(e.start == v) - int(e.end == v) for e in graph.edges]
            for v in graph.vertices
        ]
    )
    all_rows = np.array(list(product((-1, 0, 1), repeat=space.size)), dtype=np.int32)
    charges = all_rows.reshape(len(all_rows), copies, -1) @ incidence.T
    basis = all_rows[np.all(charges % 3 == 0, axis=(1, 2))]
    free = [g * graph.n_edges + i for g in range(copies) for i in space.topology.free]
    coord = basis[:, free]
    lookup = {tuple(x): i for i, x in enumerate(coord)}
    assert len(lookup) == 3 ** len(free) == len(basis)
    q = np.zeros((len(basis), len(basis)))
    for i, x in enumerate(coord):
        if not free:
            q[i, i] = 1
            continue
        for indices in combinations(range(len(free)), draws):
            choices = [(-1, 1) if adjacent else (-1, 0, 1)] * draws
            for values in product(*choices):
                y = x.copy()
                for pos, value in zip(indices, values, strict=True):
                    y[pos] = (x[pos] + value + 1) % 3 - 1 if adjacent else value
                q[i, lookup[tuple(y)]] += 1 / (
                    comb(len(free), draws) * len(choices[0]) ** draws
                )
    sampler = MetropolisU1Gauge(
        space, n_edges=draws, adjacency=adjacent, n_chains=len(basis) * 1536
    )
    assert isinstance(MetropolisSampler(space).rule, U1GaugeRule)
    check_kernel(
        sampler,
        basis,
        q,
        replicates=1536,
        parameters=jnp.linspace(-0.17, 0.23, space.size),
    )


@pytest.mark.parametrize(
    "settings,error",
    [
        ({"n_edges": False}, TypeError),
        ({"n_edges": 1.1}, TypeError),
        ({"n_edges": 0}, ValueError),
        ({"adjacency": 1}, TypeError),
    ],
)
def test_gauge_coordinate_count_and_mode_validation(settings, error):
    with pytest.raises(error):
        U1GaugeRule(**settings)


def test_wrong_hilbert_and_too_many_gauge_coordinates():
    with pytest.raises(TypeError, match="U1GaugeInvariantHilbert"):
        MetropolisU1Gauge(levels())
    space = U1GaugeInvariantHilbert(Graph([(A, A)]), cutoff=1, auto_constraint=True)
    with pytest.raises(ValueError, match="free U"):
        MetropolisU1Gauge(space, n_edges=2)
