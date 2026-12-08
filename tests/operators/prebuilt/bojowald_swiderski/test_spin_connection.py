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


"""Independent radial finite differences for the spherical spin connection."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt.bojowald_swiderski import (
    BojowaldSwiderskiVertexConstraintOperator,
)


def chain_state(graph, radial, angular):
    state = np.zeros(len(graph.edges), dtype=np.int32)
    for i, vertex in enumerate(graph.vertices_k):
        (edge,), _ = graph.get_edges_at_k_vertex(vertex)
        state[graph.edge_to_index(edge)] = angular[i]
        if i < len(radial):
            _, (right,) = graph.get_kminus_kplus(vertex)
            state[graph.edge_to_index(right)] = radial[i]
    return state


def diagonal(radial, angular, v, left, right, delta, gamma):
    def k(i):
        if i < 0:
            return left
        if i >= len(radial):
            return right
        return radial[i]

    def mu(i):
        return angular[i] if 0 <= i < len(angular) else 0

    def flux(i):
        return (k(i - 1) + k(i)) / 2

    def slope(i):
        mean = (abs(mu(i)) + abs(mu(i + 1))) / 2
        return (flux(i + 1) - flux(i)) / mean if mean else 0

    def spin_connection(i):
        return (slope(i - 1) - slope(i)) / 4

    K = 2 * flux(v)
    X = abs(mu(v)) * (np.sqrt(abs(K + 1)) - np.sqrt(abs(K - 1)))
    P = np.clip(2 * mu(v) / delta, -1, 1) * np.sqrt(abs(K))
    connection = spin_connection(v)
    derivative = spin_connection(v + 1) - connection
    return -2 * X - 4 * gamma**2 * delta**2 * ((1 - connection**2) * X + derivative * P)


@pytest.mark.parametrize("vertex", [1, 2, -2])
@pytest.mark.parametrize("boundary", [(0, 0), (-3, 4)])
@pytest.mark.parametrize("delta", [2, 4])
def test_spin_connection_and_its_forward_difference_at_interior_and_boundary(
    vertex, boundary, delta
):
    graph = HalfLadderGraph(5)
    hilbert = U1Hilbert(graph, cutoff=4)
    n = len(graph.vertices_k)
    v = vertex % n
    rng = np.random.default_rng(349)
    radial = rng.integers(-4, 5, (6, n - 1)).tolist()
    angular = rng.integers(-4, 5, (6, n)).tolist()
    # Singular inverse-transverse fluxes contribute zero at a vanishing link average.
    angular[0] = [0] * n
    angular[1][v - 1 : v + 1] = [0, 0]
    angular[2][v : v + 2] = [0, 0]
    states = jnp.asarray(
        [chain_state(graph, k, mu) for k, mu in zip(radial, angular, strict=True)]
    )
    gamma = 0.71
    action = BojowaldSwiderskiVertexConstraintOperator(
        hilbert,
        graph.vertices_k[v],
        delta=delta,
        immirzi=gamma,
        include_gamma_terms=True,
        outer_km_constant=boundary[0],
        outer_kp_constant=boundary[1],
    )
    expected = [
        diagonal(k, mu, v, *boundary, delta, gamma)
        for k, mu in zip(radial, angular, strict=True)
    ]
    for op in (action, action.adjoint):
        targets, mels = op.get_conn_padded(states)
        measured = jnp.where(jnp.all(targets == states[:, None], axis=-1), mels, 0).sum(
            axis=-1
        )
        np.testing.assert_allclose(measured, expected, rtol=3e-6, atol=2e-6)


@pytest.mark.parametrize("step,gamma", [(1, 0), (0.5, 1)])
def test_difference_equation_requires_nonzero_immirzi_and_integer_charge_steps(
    step, gamma
):
    graph = HalfLadderGraph(3)
    with pytest.raises(ValueError):
        BojowaldSwiderskiVertexConstraintOperator(
            U1Hilbert(graph, cutoff=2, step=step),
            graph.vertices_k[1],
            delta=2,
            immirzi=gamma,
        )
