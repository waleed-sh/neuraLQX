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


"""Area, volume, curvature and directed minimal-loop amplitudes."""

from itertools import permutations

import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.hilbert.u1 import U1Hilbert
from neuralqx.lqx import LqxWCL3D
from neuralqx.lqx import LqxWCL4D
from neuralqx.operator.prebuilt import wcl

from ..reference import assert_adjoint_rows
from ..reference import dense_rows
from ..reference import star
from ..reference import tetrahedron
from ..reference import two_loops


@pytest.mark.parametrize("planar", [True, False])
def test_wcl_volume_functional_calculus(planar):
    graph = star(planar)
    hilbert = U1Hilbert(graph, cutoff=4, gauge_dimensions=3)
    state = np.array([2, 0, 0, 0, 3, 0, 0, 0, 4])
    vertex = next(v for v in graph.vertices if len(graph.edges_at(v)) == 3)
    charges = state.reshape(3, 3).T
    raw = np.zeros(3) if planar else 0.0
    for edges in permutations(graph.edges_at(vertex), 2 if planar else 3):
        q = [charges[graph.edge_to_index(edge)] for edge in edges]
        contribution = (
            np.cross(q[0], q[1]) if planar else np.dot(q[0], np.cross(q[1], q[2]))
        )
        raw = raw + graph.signs[vertex][edges] * contribution
    expected = np.linalg.norm(raw) if planar else np.sqrt(abs(raw))
    cls = wcl.PlanarVolumeOperator if planar else wcl.VolumeOperator
    for squared in (False, True):
        _, mels = cls(hilbert, vertex, squared=squared).get_conn_padded(
            state, use_streaming=False
        )
        np.testing.assert_allclose(mels[0], expected ** (2 if squared else 1))
    if planar:
        _, mels = cls(hilbert, vertex, sqrt=True).get_conn_padded(
            state, use_streaming=False
        )
        np.testing.assert_allclose(mels[0], np.sqrt(expected))
        _, mels = cls(hilbert, vertex, squared=True, sqrt=True).get_conn_padded(
            state, use_streaming=False
        )
        np.testing.assert_allclose(mels[0], expected)


def test_wcl_area_differences_and_gauss():
    graph = star()
    hilbert = U1Hilbert(graph, cutoff=5, gauge_dimensions=3)
    state = np.array([3, 0, 0, 0, 4, 0, 0, 0, 5])
    cases = [
        (wcl.AreaOperator(hilbert, (0, 1)), 7),
        (wcl.AreaOperator(hilbert, (0, 1), squared=True), 25),
        (wcl.AreaDifferenceSquaredOperator(hilbert, (0, 1)), 1),
        (wcl.AreaDifferenceSquaredSurfacesOperator(hilbert, ((0, 1), (2,))), 4),
        (wcl.GaussConstraintOperator(hilbert), 100),
    ]
    for operator, value in cases:
        xp, mels = operator.get_conn_padded(state, use_streaming=False)
        np.testing.assert_array_equal(xp[0], state)
        np.testing.assert_allclose(mels[0], value)
    small = U1Hilbert(graph, cutoff=1)
    _, mels = wcl.GaussConstraintOperator(small, modular=True).get_conn_padded(
        np.ones(3, dtype=int), use_streaming=False
    )
    np.testing.assert_allclose(mels[0], 3)


def test_wcl_thiemann_triangulation_coefficients_and_orientation():
    graph = tetrahedron()
    hilbert = U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    center = graph.vertices[0]
    incident = [edge for edge in graph.edges if center in edge.vertices]
    assert all(edge.start == center for edge in incident)
    op = wcl.Thiemann3p1VertexConstraintOperator(hilbert, center)
    # The retained permutations are (0,1,2), (0,2,1), (1,2,0).
    # Their parities are +,-,+, their reorientation signs are all negative,
    # and the upstream vertex normalization counts the two positive parities.
    assert len(op._terms) == 3
    np.testing.assert_allclose(
        [term.coefficient for term in op._terms], [-0.5, 0.5, -0.5]
    )
    for term, (first, second, segment) in zip(
        op._terms, ((0, 1, 2), (0, 2, 1), (1, 2, 0)), strict=True
    ):
        directions = dict(
            zip(term.loop_sites_by_copy[0], term.loop_directions, strict=True)
        )
        assert directions[graph.edge_to_index(incident[first])] == +1
        assert directions[graph.edge_to_index(incident[second])] == -1
        assert term.segment_sites[0] == graph.edge_to_index(incident[segment])

    v, a, b, c, d, e = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 0), (2, 2, 0)
    graph = Graph(
        [(v, a), (v, b), (v, c), (a, d), (d, b), (a, e), (e, b)], is_planar=False
    )
    hilbert = U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    op = wcl.Thiemann3p1VertexConstraintOperator(hilbert, v)
    assert len(op._terms) == 2
    # Two loops share the same incident pair. Each receives half its weight.
    np.testing.assert_allclose([term.coefficient for term in op._terms], [-0.25, -0.25])

    planar = U1Hilbert(two_loops(), cutoff=2, gauge_dimensions=3)
    op = wcl.Thiemann2p1VertexConstraintOperator(planar, (0, 0, 0))
    assert len(op._terms) == 2
    np.testing.assert_array_equal([term.weight for term in op._terms], [1, 1])


def test_cyclic_loop_curvature_is_positive_and_identity_conjugates():
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    graph = Graph([(a, b), (b, c), (c, a)], is_planar=True)
    hilbert = U1Hilbert(graph, cutoff=1)
    loop = graph.dressed_minimal_loops()[0]
    shift = dense_rows(wcl.MinimalLoopHolonomyOperator(hilbert, loop))
    eye = np.eye(hilbert.dimension)
    np.testing.assert_allclose(shift @ shift.T, eye)
    curvature = dense_rows(wcl.OneMinusHalfHolonomyOperator(hilbert, loop))
    np.testing.assert_allclose(curvature, (eye - shift).T @ (eye - shift) / 2)
    assert np.linalg.eigvalsh(curvature).min() > -1e-12
    identity = wcl.IdentityOperator(hilbert, 2 + 3j)
    np.testing.assert_allclose(dense_rows(identity.adjoint), (2 - 3j) * eye)


@pytest.mark.parametrize(
    "model_type,graph", [(LqxWCL3D, two_loops()), (LqxWCL4D, tetrahedron())]
)
def test_wcl_thiemann_adjoint_and_copy_selection(model_type, graph):
    hilbert = U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    model = model_type(hilbert)
    vertex = max(graph.vertices, key=lambda v: len(graph.edges_at(v)))
    operator = model.thiemann_regularized_constraint(vertex)
    rng = np.random.default_rng(18)
    states = rng.integers(-2, 3, (3, hilbert.size))
    assert_adjoint_rows(operator, states)
    for copy in range(3):
        shift = model.get_holonomy(0, dimension=1, copy=copy)
        xp, _ = shift.get_conn_padded(
            np.zeros(hilbert.size, dtype=int), use_streaming=False
        )
        expected = np.zeros(hilbert.size, dtype=int)
        expected[copy * hilbert.tiny_size] = 1
        np.testing.assert_array_equal(xp[0], expected)
        assert_adjoint_rows(shift, states)
    h = model.get_holonomy(0)
    assert_adjoint_rows(h, states)
    loop = graph.dressed_minimal_loops()[0]
    assert_adjoint_rows(model.minimal_loop_holonomy(loop), states)
    assert_adjoint_rows(model.one_minus_half_holonomy(loop), states)
    assert_adjoint_rows(model.curvature_constraint, states)
