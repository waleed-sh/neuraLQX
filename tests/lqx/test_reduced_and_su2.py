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


"""Spectra and finite-difference dynamics of the shipped reduced and SU(2) models."""

import numpy as np
import pytest

from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.lqx import LqxEuclideanSU2
from neuralqx.lqx import LqxQR
from neuralqx.lqx import LqxSphericalBojowaldSwiderski
from neuralqx.lqx import LqxSphericalBoSw
from neuralqx.lqx import LqxSU2
from tests.operators.prebuilt.bojowald_swiderski.test_difference_equation import (
    spherical_reference,
)
from tests.operators.prebuilt.qr.test_flux_ladders import domain
from tests.operators.prebuilt.reference import dense_rows
from tests.operators.prebuilt.reference import star
from tests.operators.prebuilt.su2.reference import triangle_graph

from .test_wcl import action


@pytest.mark.parametrize("step", [1.0, 0.5])
@pytest.mark.parametrize("n", [1, 2, 7])
def test_qr_ladder_boundaries_flux_and_adjoint(step, n):
    h = domain(step)
    m = LqxQR(h)
    values = np.asarray(h.all_states()).ravel()
    assert "LqxQR" in repr(m)
    for inverse in [False, True]:
        ref = np.where(
            values == 0, 0, np.maximum(values, step) ** (-0.5 if inverse else 0.5)
        )
        np.testing.assert_allclose(
            dense_rows(m.flux(0, power=0.5, inverse=inverse)), np.diag(ref), atol=5e-7
        )
    forward = np.eye(len(values), k=n)
    for op, ref in [
        (m.get_holonomy(0, n=n), forward),
        (m.creation(0, n=n), forward),
        (m.get_holonomy(0, n=n, adjoint=True), forward.T),
        (m.annihilation(0, n=n), forward.T),
    ]:
        np.testing.assert_array_equal(dense_rows(op), ref)
    with pytest.raises(NotImplementedError):
        _ = m.holonomy


def test_qr_lapse_scales_only_the_euclidean_contribution():
    h = U1Hilbert(star(), cutoff=1, positive_qn=True)
    m = LqxQR(h)
    gamma = 0.83
    eu = dense_rows(m.get_euclidean_constraint(immirzi=gamma))
    lo = dense_rows(m.get_lorentzian_constraint(immirzi=gamma))
    for lapse in (0, -1.7, 2.1):
        tot = dense_rows(m.total_constraint(lapse=lapse, immirzi=gamma))
        np.testing.assert_allclose(tot, lapse * eu + lo, atol=3e-5)
        np.testing.assert_allclose(tot, tot.conj().T, atol=4e-6)


@pytest.mark.parametrize("delta,immirzi", [(2, 0.7), (4, 1.3)])
@pytest.mark.parametrize("adjoint", [False, True])
def test_spherical_vertex_equation_uses_physical_step_orientation_and_immirzi(
    delta, immirzi, adjoint
):
    g = HalfLadderGraph(5)
    h = U1Hilbert(g, cutoff=3)
    m = LqxSphericalBoSw(h, delta=delta, immirzi=immirzi)
    assert LqxSphericalBoSw is LqxSphericalBojowaldSwiderski
    assert tuple(m.inner_vertices) == tuple(g.vertices_k[2:-2]) and "delta=" in repr(m)
    x = np.random.default_rng(515).integers(-3, 4, (3, h.size))
    for v in m.inner_vertices:
        vertex = m.spherical_hamiltonian_on_vertex(
            v, adjoint=adjoint, include_gamma_terms=False
        )
        op = m.get_euclidean_constraint(v, adjoint=adjoint, include_gamma_terms=False)
        xp, mels = action(op, x)
        for i, row in enumerate(x):
            expected, k = spherical_reference(vertex, row)
            np.testing.assert_array_equal(xp[i], expected)
            np.testing.assert_allclose(mels[i], k, atol=2e-5, rtol=4e-6)
        s = vertex._stencil
        radial = x[:, s.idx_km] + x[:, s.idx_kp]
        np.testing.assert_allclose(
            action(m.spherical_Ex(v), x)[1][:, 0], 0.5 * immirzi * radial, atol=1e-6
        )
        np.testing.assert_allclose(
            action(m.get_volume(v, shift=2), x)[1][:, 0],
            abs(x[:, s.idx_mu]) * np.sqrt(abs(radial + 2)),
            atol=2e-6,
        )
    assert len(m.hamiltonian_list(alternative=adjoint)) == len(m.inner_vertices)
    assert len(m.get_constraint_terms()) == len(m.inner_vertices)
    xp, _mel = action(m.get_holonomy(0, adjoint=adjoint), x)
    ref = x.copy()
    ref[:, 0] = (ref[:, 0] + 3 + (-1 if adjoint else 1)) % 7 - 3
    np.testing.assert_array_equal(xp[:, 0], ref)
    np.testing.assert_array_equal(action(m.number(0), x)[1][:, 0], x[:, 0])
    for name in ("volume", "holonomy"):
        with pytest.raises(NotImplementedError):
            getattr(m, name)


@pytest.mark.parametrize(
    "settings",
    [{"delta": True}, {"delta": 0}, {"delta": 3}, {"delta": 1.5}, {"immirzi": 0}],
)
def test_spherical_model_validates_graph_and_discretization(settings):
    with pytest.raises(ValueError):
        LqxSphericalBoSw(U1Hilbert(HalfLadderGraph(3), cutoff=2), **settings)
    with pytest.raises(ValueError, match="HalfLadder"):
        LqxSphericalBoSw(U1Hilbert(star(), cutoff=1))


@pytest.mark.parametrize("flux", [0.5, 2])
@pytest.mark.installed_wheel
@pytest.mark.parametrize("normalize", [False, True])
def test_su2_characters_casimir_and_bivalent_gauge_invariant_volume(flux, normalize):
    g = triangle_graph()
    h = SU2Hilbert(g, two_j_max=3, exact=True)
    m = LqxSU2(h, flux_scale=flux, volume_method="spectral")
    assert LqxEuclideanSU2 is LqxSU2 and "flux_scale=" in repr(m)
    assert m.gauge_dimensions == 3 and m.admissible_vertices == tuple(g.vertices)
    loop = g.dressed_minimal_loops()[0]
    W = np.eye(4, k=1) + np.eye(4, k=-1)
    for getter in (m.get_holonomy, m.loop_holonomy, m.minimal_loop_holonomy):
        np.testing.assert_allclose(dense_rows(getter(loop, adjoint=True)), W, atol=6e-6)
    for loops in (None, [], [loop, loop]):
        n = 1 if loops is None else len(loops)
        ref = (1 if normalize and n else n) * (np.eye(4) - 0.5 * W)
        np.testing.assert_allclose(
            dense_rows(m.get_curvature_constraint(loops, normalize=normalize)),
            ref,
            atol=6e-6,
        )
    j = np.arange(4) / 2
    for squared in (False, True):
        single = flux * np.sqrt(j * (j + 1))
        np.testing.assert_allclose(
            dense_rows(m.get_area([0], squared=squared)),
            np.diag(single ** (2 if squared else 1)),
            atol=2e-6,
        )
    np.testing.assert_allclose(dense_rows(m.get_volume(0)), 0, atol=1e-7)
    for name in ("area", "volume", "holonomy"):
        with pytest.raises(NotImplementedError):
            getattr(m, name)
    with pytest.raises(TypeError):
        m.get_curvature_constraint(normalize=1)


def test_bivalent_su2_vertex_annihilates_both_orderings_and_open_edges_are_adjoint():
    h = SU2Hilbert(triangle_graph(), two_j_max=1, exact=True)
    m = LqxSU2(h, lapses={0: -3})
    x = np.asarray(h.all_states())
    for i, op in enumerate(
        m.thiemann_quadratic_constraint(alternative=True, apply_lapse=True)
    ):
        np.testing.assert_array_equal(action(op.operator, x)[1], 0)
        np.testing.assert_array_equal(
            action(m.get_euclidean_constraint(i, adjoint=True, apply_lapse=True), x)[1],
            0,
        )
    forward = m.edge_holonomy(0, two_a=1, two_b=-1)
    reverse = m.edge_holonomy(0, two_a=1, two_b=-1, adjoint=True)
    from tests.operators.prebuilt.reference import assert_adjoint_rows

    labels = np.zeros((3, forward.hilbert.size), np.int32)
    labels[:, 0] = [0, 1, 2]
    assert_adjoint_rows(forward, labels)
    for a, b in zip(
        action(reverse, labels), action(forward.adjoint, labels), strict=True
    ):
        np.testing.assert_allclose(a, b)
    for kwargs in (
        {"hamiltonian_backend": "unknown"},
        {"flux_scale": 0},
        {"volume_method": "unknown"},
    ):
        with pytest.raises(ValueError):
            LqxSU2(h, **kwargs)


def test_four_valent_su2_constraint_scales_with_volume_lapse_and_complex_coupling():
    from neuralqx.graph import Graph

    # Two independent loops retain the full central intertwiner space without
    # introducing unrelated nondegenerate vertices into this local comparison.
    a, b, c, d, e = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1)
    graph = Graph([(a, b), (b, c), (c, a), (a, d), (d, e), (e, a)], is_planar=False)
    h = SU2Hilbert(graph, two_j_max=1, exact=True)
    v = next(vertex for vertex in graph.vertices if len(graph.edges_at(vertex)) == 4)
    reference = LqxSU2(
        h,
        hamiltonian_prefactor=1.0,
        hamiltonian_backend="table",
        volume_method="spectral",
    )
    base = np.asarray(reference.vertex_constraint(v).to_dense())
    assert np.linalg.norm(base) > 0.01
    prefactor = 0.6 + 0.7j
    flux = 1.5
    lapse = -0.4
    model = LqxSU2(
        h,
        hamiltonian_prefactor=prefactor,
        flux_scale=flux,
        lapses={v: lapse},
        hamiltonian_backend="table",
        volume_method="spectral",
    )
    for apply_lapse in (False, True):
        expected = base * prefactor * flux**1.5 * (lapse if apply_lapse else 1.0)
        forward = model.get_euclidean_constraint(v, apply_lapse=apply_lapse)
        backward = model.get_euclidean_constraint(
            v, adjoint=True, apply_lapse=apply_lapse
        )
        np.testing.assert_allclose(dense_rows(forward), expected, atol=6e-6, rtol=3e-5)
        np.testing.assert_allclose(
            dense_rows(backward), expected.conj().T, atol=6e-6, rtol=3e-5
        )
