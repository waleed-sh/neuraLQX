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


"""Independently oriented incidence matrices and cyclic translations of charge networks."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt import wcl


@pytest.mark.installed_wheel
@pytest.mark.jaxjit
@pytest.mark.parametrize("topology", ["self-loop-bridge", "parallel", "triangle"])
@pytest.mark.parametrize("copies,step", [(1, 1), (2, 0.5)])
@pytest.mark.parametrize("modular", [True, False])
def test_gauss_spectrum_is_the_squared_oriented_divergence(
    topology, copies, step, modular
):
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
    arrows = {
        "self-loop-bridge": ((0, 0), (0, 1)),
        "parallel": ((0, 1), (1, 0), (0, 1)),
        "triangle": ((0, 1), (2, 1), (2, 0)),
    }[topology]
    graph = Graph([(vertices[u], vertices[v]) for u, v in arrows], is_planar=True)
    h = U1Hilbert(graph, cutoff=1, step=step, gauge_dimensions=copies)
    op = wcl.GaussConstraintOperator(h, modular=modular)
    incidence = np.zeros((3, len(arrows)), int)
    for edge, (u, v) in enumerate(arrows):
        incidence[v, edge] += 1
        incidence[u, edge] -= 1
    if copies == 1:
        states = np.array(list(product([-1, 0, 1], repeat=h.size)))
    else:
        states = step * np.random.default_rng(815).integers(-2, 3, (64, h.size))
    divergence = states.reshape(-1, copies, len(arrows)) @ incidence.T
    if modular:
        divergence = (divergence + 1) % (2 + step) - 1
    expected = (divergence**2).sum(axis=(1, 2))
    xp, m = jax.jit(lambda action, x: action.get_conn_padded(x))(
        op, jnp.asarray(states, dtype=h.dtype)
    )
    np.testing.assert_array_equal(xp[:, 0], states)
    np.testing.assert_array_equal(m[:, 0], expected)
    assert op.adjoint is op and op.is_diagonal


def translations(states, shifts, h):
    # Work in integer ticks so the reference works on integer and half-step grids.
    tick = np.rint((states - h.q_min) / h.q_step).astype(int)
    return h.q_min + h.q_step * ((tick + shifts) % h.local_size)


@pytest.mark.parametrize("step,copies", [(1, 1), (0.5, 2), (1, 3)])
@pytest.mark.parametrize("inverse", [False, True])
def test_holonomies_preserve_cyclic_norm_and_component_order(step, copies, inverse):
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    h = U1Hilbert(
        Graph([(a, b), (c, b), (c, a)]), cutoff=1, step=step, gauge_dimensions=copies
    )
    states = np.stack(
        (np.full(h.size, -1), np.full(h.size, 1), np.zeros(h.size))
    ).astype(h.dtype)
    edge = 1
    sign = -1 if inverse else 1
    delta = np.zeros((copies, h.size), int)
    for g in range(copies):
        delta[g, 3 * g + edge] = sign
    nd = wcl.NDU1HolonomyOperator(h, edge, adjoint_flag=inverse)
    x, m = nd.get_conn_padded(states)
    np.testing.assert_array_equal(x, translations(states[:, None, :], delta, h))
    np.testing.assert_array_equal(m, 1)
    for g in range(copies):
        single = wcl.U1HolonomyOperator(h, edge, copy=g, adjoint_flag=inverse)
        np.testing.assert_array_equal(
            single.get_conn_padded(states)[0][:, 0, :], x[:, g, :]
        )
        np.testing.assert_array_equal(
            single.adjoint.get_conn_padded(x[:, g, :])[0][:, 0, :], states
        )
        num = wcl.NumberOperator(h, edge, copy=g)
        np.testing.assert_array_equal(
            num.get_conn_padded(states)[1][:, 0], states[:, 3 * g + edge]
        )


@pytest.mark.parametrize("steps", [(1, -1, 1), (1, 1, 1), (1, -1, -1)])
@pytest.mark.parametrize("repeat_edge", [False, True])
def test_dressed_loop_winding_curvature_and_adjoint(steps, repeat_edge):
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    h = U1Hilbert(Graph([(a, b), (c, b), (c, a)]), cutoff=1, gauge_dimensions=2)
    edges = (0, 1, 0) if repeat_edge else (0, 1, 2)
    loop = tuple(
        (h.graph.edges[e], {"type": "creation" if s > 0 else "annihilation"})
        for e, s in zip(edges, steps, strict=True)
    )
    states = np.array([[-1, 0, 1, 1, 1, 1], [1, 1, -1, -1, 1, 0]], np.int32)
    expected = []
    for g in range(2):
        shift = np.zeros(6, int)
        np.add.at(shift, np.array(edges) + 3 * g, np.array(steps))
        forward, back = translations(states, shift, h), translations(states, -shift, h)
        op = wcl.MinimalLoopHolonomyOperator(h, loop, copy=g)
        np.testing.assert_array_equal(op.get_conn_padded(states)[0][:, 0], forward)
        np.testing.assert_array_equal(op.adjoint.get_conn_padded(states)[0][:, 0], back)
        x, m = wcl.OneMinusHalfHolonomyOperator(h, loop, copy=g).get_conn_padded(states)
        np.testing.assert_array_equal(x, np.stack((states, forward, back), axis=1))
        np.testing.assert_array_equal(m, np.broadcast_to((1, -0.5, -0.5), m.shape))
        expected.append(forward)
    multi = wcl.NDMinimalLoopHolonomyOperator(h, loop)
    np.testing.assert_array_equal(
        multi.get_conn_padded(states)[0], np.stack(expected, axis=1)
    )
