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


"""WCL charge translations, geometric spectra and vertex lapse selection."""

from itertools import permutations

import numpy as np
import pytest

from neuralqx.hilbert import U1Hilbert
from neuralqx.lqx import LqxWCL
from neuralqx.lqx import LqxWCL1D
from neuralqx.lqx import LqxWCL3D
from neuralqx.lqx import LqxWCL4D
from tests.operators.prebuilt.reference import star
from tests.operators.prebuilt.reference import tetrahedron
from tests.operators.prebuilt.reference import two_loops
from tests.operators.prebuilt.wcl.test_charge_networks import translations

CASES = ((LqxWCL1D, 1), (LqxWCL3D, 3), (LqxWCL4D, 3))


def model_for(cls, copies):
    graph = tetrahedron() if cls is LqxWCL4D else two_loops()
    return cls(U1Hilbert(graph, cutoff=1, gauge_dimensions=copies))


def action(op, x):
    return tuple(map(np.asarray, op.get_conn_padded(x, use_streaming=False)))


@pytest.mark.parametrize("cls,copies", CASES)
@pytest.mark.parametrize("adjoint", [False, True])
def test_oriented_translation_copies_and_wrapping(cls, copies, adjoint):
    m = model_for(cls, copies)
    h = m.hilbert
    assert cls.__name__ in repr(m) and m.gauge_dimensions == copies
    assert LqxWCL is LqxWCL1D
    x = np.random.default_rng(42).integers(-1, 2, (4, h.size), dtype=np.int32)
    edges = len(m.graph.edges)
    sign = -1 if adjoint else 1
    loop = tuple(
        (m.graph.edges[i], {"type": "creation" if s > 0 else "annihilation"})
        for i, s in [(0, 1), (2, -1), (0, 1)]
    )
    for name, obj, net in [
        ("get_holonomy", 1, [(1, 1)]),
        ("minimal_loop_holonomy", loop, [(0, 2), (2, -1)]),
    ]:
        f = getattr(m, name)
        expected = []
        for g in range(copies):
            delta = np.zeros(h.size, int)
            for i, k in net:
                delta[g * edges + i] = k * sign
            expected.append(translations(x, delta, h))
            xp, mel = action(f(obj, dimension=1, copy=g, adjoint=adjoint), x)
            np.testing.assert_array_equal(xp[:, 0], expected[-1])
            np.testing.assert_array_equal(mel, 1)
        xp, mel = action(f(obj, dimension=copies, adjoint=adjoint), x)
        np.testing.assert_array_equal(xp, np.stack(expected, axis=1))
        np.testing.assert_array_equal(mel, 1)
        with pytest.raises(ValueError):
            f(obj, dimension=2)
    for g in range(copies):
        np.testing.assert_array_equal(
            action(m.number(1, copy=g), x)[1][:, 0], x[:, g * edges + 1]
        )
    np.testing.assert_allclose(action(m.identity(1 + 2j), x)[1], 1 + 2j)


@pytest.mark.parametrize("cls,copies", CASES)
@pytest.mark.parametrize("normalize", [True, False])
def test_curvature_is_a_loop_laplacian_on_fourier_characters(cls, copies, normalize):
    m = model_for(cls, copies)
    h = m.hilbert
    graph = m.graph
    loops = [
        (
            (graph.edges[0], {"type": "creation"}),
            (graph.edges[1], {"type": "annihilation"}),
        ),
        ((graph.edges[2], {"type": "creation"}),),
    ]
    x = np.random.default_rng(341).integers(-1, 2, (7, h.size), dtype=np.int32)
    k = np.random.default_rng(54).integers(0, 3, h.size)
    phase = 2 * np.pi / 3
    xp, mel = action(m.get_curvature_constraint(iter(loops), normalize=normalize), x)
    ratio = np.sum(mel * np.exp(1j * phase * ((xp - x[:, None]) @ k)), axis=-1)
    ks = k.reshape(copies, -1)
    eigenvalue = np.sum(
        4 - 2 * np.cos(phase * (ks[:, 0] - ks[:, 1])) - 2 * np.cos(phase * ks[:, 2])
    )
    np.testing.assert_allclose(ratio, eigenvalue / (2 if normalize else 1), atol=3e-6)
    assert eigenvalue >= 0
    np.testing.assert_array_equal(
        action(m.get_curvature_constraint([], normalize=normalize), x)[1], 0
    )
    with pytest.raises(TypeError):
        m.get_curvature_constraint(normalize=1)
    with pytest.raises(NotImplementedError, match="edge"):
        _ = m.holonomy
    incidence = np.zeros((len(graph.vertices), len(graph.edges)), int)
    for i, edge in enumerate(graph.edges):
        incidence[graph.vertices.index(edge.start), i] -= 1
        incidence[graph.vertices.index(edge.end), i] += 1
    for modular in [False, True]:
        div = x.reshape(len(x), copies, -1) @ incidence.T
        if modular:
            div = (div + 1) % 3 - 1
        np.testing.assert_array_equal(
            action(m.gauss(modular=modular), x)[1][:, 0], (div**2).sum((1, 2))
        )


@pytest.mark.parametrize("planar", [True, False])
def test_volume_is_determined_by_oriented_fluxes_and_area_by_edge_norms(planar):
    g = star(planar)
    h = U1Hilbert(g, cutoff=5, gauge_dimensions=3)
    cls = LqxWCL3D if planar else LqxWCL4D
    m = cls(h)
    vertex = next(v for v in g.vertices if len(g.edges_at(v)) == 3)
    states = np.random.default_rng(82).integers(-5, 6, (5, h.size))
    for x in states:
        charges = x.reshape(3, 3).T
        total = np.zeros(3) if planar else 0
        for edges in permutations(g.edges_at(vertex), 2 if planar else 3):
            flux = [charges[g.edge_to_index(e)] for e in edges]
            amount = np.cross(*flux) if planar else np.dot(flux[0], np.cross(*flux[1:]))
            total += g.signs[vertex][edges] * amount
        vol = np.linalg.norm(total) if planar else np.sqrt(abs(total))
        cases = [
            (m.get_volume(vertex), vol),
            (m.get_volume(vertex, squared=True), vol**2),
        ]
        if planar:
            cases.extend(
                [
                    (m.sqrt_volume(vertex), np.sqrt(vol)),
                    (m.squared_volume(vertex), vol**2),
                ]
            )
        else:
            a, b, c = np.linalg.norm(charges, axis=1)
            cases.extend(
                [
                    (m.get_area([0, 1]), a + b),
                    (m.get_area([0, 1], squared=True), a * a + b * b),
                    (m.area_difference_squared([0, 1]), (a - b) ** 2),
                    (
                        m.area_difference_squared_surfaces([[0, 1], [2]]),
                        (a + b - c) ** 2,
                    ),
                ]
            )
        for op, expected in cases:
            xp, mel = action(op, x)
            np.testing.assert_array_equal(xp[0], x)
            np.testing.assert_allclose(mel[0], expected, atol=1e-4, rtol=3e-5)
    with pytest.raises(NotImplementedError):
        _ = m.volume
    if not planar:
        with pytest.raises(NotImplementedError):
            _ = m.area


@pytest.mark.parametrize("cls,copies", CASES)
def test_constraint_factories_select_vertices_lapses_and_quadratic_parents(cls, copies):
    m = model_for(cls, copies)
    x = np.random.default_rng(31).integers(-1, 2, (2, m.hilbert.size), dtype=np.int32)
    if copies == 1:
        for name in (
            "thiemann_regularized_constraint",
            "thiemann_quadratic_constraint",
        ):
            with pytest.raises(NotImplementedError):
                getattr(m, name)()
        for value, ref in zip(
            action(m.constraint, x), action(m.curvature_constraint, x), strict=True
        ):
            np.testing.assert_allclose(value, ref)
        return
    vertices = m.graph.vertices if cls is LqxWCL3D else m.admissible_vertices
    v = vertices[0]
    lapses = {v: -2.5}
    m = cls(m.hilbert, lapses=lapses)
    lapses[v] = 6
    term = m.thiemann_regularized_constraint(v)
    weighted = m.get_euclidean_constraint(v, apply_lapse=True)
    for adjoint in [False, True]:
        xp, a = action(term.adjoint if adjoint else term, x)
        yp, b = action(
            m.thiemann_regularized_constraint(v, adjoint=adjoint, apply_lapse=True), x
        )
        np.testing.assert_array_equal(xp, yp)
        np.testing.assert_allclose(b, -2.5 * a, atol=3e-6)
    assert weighted.vertices == (v,) and set(m.get_constraint_terms()) == set(vertices)
    for alt in (True, False):
        terms = m.thiemann_quadratic_constraint(alternative=alt, apply_lapse=True)
        assert len(terms) == len(vertices)
        xp, b = action(terms[0].operator, x)
        yp, c = action(
            m.thiemann_regularized_constraint(v, adjoint=not alt, apply_lapse=True), x
        )
        np.testing.assert_array_equal(xp, yp)
        np.testing.assert_allclose(b, c)
    with pytest.raises(NotImplementedError):
        m.thiemann_quadratic_constraint(lazy=False)
