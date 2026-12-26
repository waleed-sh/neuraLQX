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


"""SU(2) magnetic-space volume, signs and spectral calculus."""

from itertools import combinations

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.lqx import LqxSU2
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
from neuralqx.operator.prebuilt.su2 import VolumeOperator
from neuralqx.operator.prebuilt.su2._holonomy import loop_volume_vertex
from neuralqx.operator.prebuilt.su2._recoupling import density
from neuralqx.operator.prebuilt.su2._recoupling import spectral_volume

from ...precision import assert_close
from ...precision import tolerance
from .reference import magnetic_basis
from .reference import magnetic_density
from .reference import reference_loop_volume
from .reference import triangle_graph


@pytest.mark.parametrize(
    "spins,total",
    [
        ((1, 1, 1, 1), 0),
        ((1, 2, 3, 2), 0),
        ((2, 3, 1, 2), 0),
        ((1, 2, 1, 2, 2), 0),
        ((1, 1, 1, 1, 1, 1), 0),
        ((1, 1, 2, 1, 1, 2), 0),
        ((0, 1, 2, 1, 1), 1),
        ((2, 1, 1, 1), 1),
    ],
)
def test_every_triple_against_magnetic_definition(spins, total):
    _, basis = magnetic_basis(spins, total, total)
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=2e-14)
    for triple in combinations(range(len(spins)), 3):
        triples = ((*triple, 1),)
        actual = density(spins, triples, total).toarray()
        expected = basis.T @ magnetic_density(spins, triples) @ basis
        np.testing.assert_allclose(actual, expected, atol=2e-14)


def test_four_half_spins_known_volume_and_gauge_trivalent_zero():
    q = density((1, 1, 1, 1), ((0, 1, 2, 1),)).toarray()
    np.testing.assert_allclose(
        np.linalg.eigvalsh(q), [-np.sqrt(3) / 32, np.sqrt(3) / 32], atol=1e-15
    )
    np.testing.assert_allclose(
        spectral_volume(q), np.eye(2) * np.sqrt(np.sqrt(3) / 32), atol=1e-15
    )
    np.testing.assert_allclose(
        density((2, 2, 2), ((0, 1, 2, 1),)).toarray(), 0, atol=1e-15
    )


@pytest.mark.parametrize(
    "ket,bra,inc,out,segment",
    [
        ((1, 1, 1, 1), (0, 0, 1, 1), 0, 1, 2),
        ((1, 1, 1, 1), (2, 1, 2, 1), 2, 0, 3),
        ((1, 2, 1, 2), (2, 1, 1, 2), 1, 0, 2),
        ((1, 1, 2), (2, 2, 2), 0, 1, 2),
        ((1, 1, 1, 1, 2), (0, 2, 1, 1, 2), 0, 1, 4),
    ],
)
def test_covariant_volume_insertion_against_unreduced_reference(
    ket, bra, inc, out, segment
):
    triples = tuple(
        (*triple, (-1) ** i)
        for i, triple in enumerate(combinations(range(len(ket)), 3))
    )
    actual = loop_volume_vertex(bra, ket, inc, out, segment, triples)
    expected = reference_loop_volume(bra, ket, inc, out, segment, triples)
    np.testing.assert_allclose(actual, expected, atol=3e-13)


@pytest.mark.parametrize("spins", [(1, 1, 1, 1), (1, 2, 1, 2, 2), (1, 1, 1, 1, 1, 1)])
def test_matrix_free_volume_action_and_kernel(spins):
    triples = tuple(
        (*t, (-1) ** i) for i, t in enumerate(combinations(range(len(spins)), 3))
    )
    action = VertexVolumeAction(spins, triples, order=128, maxiter=100)
    q = density(spins, triples).toarray()
    vector = np.random.default_rng(42).normal(size=len(action.channels))
    value, residuals = jax.jit(lambda op, x: op.apply(x))(action, jnp.asarray(vector))
    assert_close(value, spectral_volume(q) @ vector, atol=3e-10)
    assert np.max(residuals) < tolerance(single=3e-6, double=1e-8)
    assert np.isfinite(value).all()
    values, vectors = np.linalg.eigh(q)
    for index in np.flatnonzero(abs(values) < 1e-13):
        value, _ = action.apply(jnp.asarray(vectors[:, index]))
        assert_close(value, 0, atol=2e-9)


def test_large_four_valent_sector_has_linear_storage():
    # 2001 recoupling channels, with only 4000 density entries. In particular,
    # this does not allocate a 2001**2 volume or magnetic tensor-product array.
    action = VertexVolumeAction((2000,) * 4, ((0, 1, 2, 1),), maxiter=8)
    assert len(action.channels) == 2001
    assert action._values.shape == (4000,)
    vector = jnp.arange(2001, dtype=jnp.float64)
    value = jax.jit(lambda op, x: op.apply_q(x))(action, vector)
    assert np.isfinite(value).all()
    assert_close(jnp.vdot(vector, value).real, 0, atol=1e-6)


def test_zero_cutoff_and_planar_volume():
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=0, exact=True)
    loop = hilbert.graph.dressed_minimal_loops()[0]
    assert_close(HolonomyOperator(hilbert, loop).to_dense(), [[0]])
    assert_close(VolumeOperator(hilbert, 0).to_dense(), [[0]])
    assert_close(EuclideanVertexConstraint(hilbert, 0).to_dense(), [[0]])


def test_model_quadratic_ordering_and_srq_hamiltonian(k5):
    model = LqxSU2(k5, volume_method="srq", srq_order=128, srq_maxiter=32)
    for v in (0, 1):
        h = model.vertex_constraint(v)
        reference = h.replace(volume_method="spectral")
        matrix = np.asarray(h.to_dense())
        assert_close(matrix, reference.to_dense(), atol=2e-11)
        assert_close(h.adjoint.to_dense(), matrix.conj().T, atol=1e-15)
    hhdag = model.thiemann_quadratic_constraint()
    hdagh = model.thiemann_quadratic_constraint(alternative=True)
    assert all(x.operator.adjoint_flag for x in hhdag)
    assert all(not x.operator.adjoint_flag for x in hdagh)
    with pytest.raises(TypeError, match="adjoint"):
        model.thiemann_quadratic_constraint(adjoint=False)
    with pytest.raises(TypeError, match="ordering"):
        model.thiemann_quadratic_constraint(ordering="HHdag")
    assert model.get_volume(0).method == "srq"


@pytest.mark.parametrize(
    "spins", [(1, 1, 1, 1), (2, 3, 1, 2), (1, 1, 1, 1, 2), (1, 1, 1, 1, 1, 1)]
)
def test_srq_covariant_insertions_against_magnetic_reference(spins):
    from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation

    bra = (spins[0] + 1, spins[1] + 1, *spins[2:])
    triples = tuple(
        (*t, (-1) ** i) for i, t in enumerate(combinations(range(len(spins)), 3))
    )
    actual = loop_volume_vertex(
        bra, spins, 0, 1, 2, triples, VolumeEvaluation("srq", order=128, maxiter=128)
    )
    expected = reference_loop_volume(bra, spins, 0, 1, 2, triples)
    assert_close(actual, expected, atol=5e-10)


def test_srq_failed_covariant_solve_is_an_error():
    from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation

    q = density((2, 2, 2, 3), ((0, 1, 2, 1), (1, 2, 3, -1)), total=1)
    with pytest.raises(ArithmeticError, match="shifted solve failed"):
        VolumeEvaluation("srq", maxiter=1).apply(q, np.eye(q.shape[0]))
