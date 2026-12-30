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


"""Spectral regressions for the CPU eigensolver on native operators."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.operators.symbolic.reference import spin_space

import jax
import neuralqx as nqx
from neuralqx.operator import symbolic as s
from neuralqx.operator.prebuilt.su2 import AreaOperator


def _check(matrix, result, k, *, atol=2e-11):
    values, vectors = result
    assert isinstance(values, np.ndarray) and isinstance(vectors, np.ndarray)
    assert values.dtype == np.float64 and values.shape == (k,)
    assert vectors.shape == (len(matrix), k)
    assert np.all(np.diff(values) >= 0)
    np.testing.assert_allclose(
        values, np.linalg.eigvalsh(matrix)[:k], atol=atol, rtol=atol
    )
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=atol, rtol=atol)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(k), atol=atol)


def test_periodic_ising_keeps_duplicate_paths_without_materialising_the_matrix(
    monkeypatch,
):
    n = 8
    bonds = [(i, (i + 1) % n) for i in range(n)]
    x = s.site("i").value
    op = (
        s.SymbolicOperatorBuilder(
            spin_space(0.5, n),
            "Ising",
            hermitian=True,
            dtype="float64" if jax.config.x64_enabled else "float32",
        )
        .for_each(("i", "j"), over=bonds)
        .emit(matrix_element=-x * s.site("j").value)
        .for_each_site("i")
        .emit(s.write("i", -x), matrix_element=-1.0)
        .compile(deduplicate_connected_components=False)
    )

    def forbidden(*args, **kwargs):
        pytest.fail(
            "A partial solve must not materialise a dense matrix or the whole basis."
        )

    monkeypatch.setattr(sparse.csr_matrix, "toarray", forbidden)
    monkeypatch.setattr(type(op.hilbert), "all_states", forbidden)
    monkeypatch.setattr(type(op), "to_sparse", forbidden)
    indices = np.arange(2**n)
    spins = 2 * ((indices[:, None] >> np.arange(n)) & 1) - 1
    matrix = np.diag(-np.sum(spins * np.roll(spins, 1, axis=1), axis=1)).astype(float)
    for bit in range(n):
        matrix[indices, indices ^ (1 << bit)] = -1
    result = nqx.exact.lanczos_ed(op, k=3, chunk_size=31, compute_eigenvectors=True)
    _check(matrix, result, 3)


def test_su2_area_spectrum_does_not_skip_the_vacuum_or_repeated_levels():
    space = nqx.hilbert.SU2Hilbert(nqx.graph.K5Graph(), two_j_max=1, exact=True)
    area = AreaOperator(space, tuple(range(space.n_edges)))
    assert space.n_states == 140
    spectrum = nqx.exact.lanczos_ed(area, k=12, chunk_size=17)
    np.testing.assert_allclose(
        spectrum, np.sqrt(0.75) * np.array([0] + [3] * 10 + [4]), rtol=2e-6
    )


@pytest.mark.parametrize("phase", [1.0, 1j])
@pytest.mark.parametrize("seed", [0, 17])
def test_singular_nondiagonal_action_preserves_the_complete_lowest_subspace(
    phase, seed
):
    # An isolated vacuum plus three independent rank-one constraints. A Krylov
    # search initialised with H@v can lose the vacuum even at tiny residuals.
    pair = np.array([[1, -phase], [-np.conj(phase), 1]])
    h = sparse.block_diag(
        [np.zeros((1, 1)), pair, pair, pair, np.diag(np.arange(4, 33))]
    )
    operator = nqx.operator.SparseMatrixOperator.from_scipy(levels(h.shape[0]), h)
    matrix = h.toarray()
    result = nqx.exact.lanczos_ed(
        operator, k=5, compute_eigenvectors=True, seed=seed, chunk_size=7
    )
    _check(matrix, result, 5)
    _, vectors = result
    reference = np.linalg.eigh(matrix)[1][:, :4]
    np.testing.assert_allclose(
        vectors[:, :4] @ vectors[:, :4].conj().T,
        reference @ reference.conj().T,
        atol=1e-11,
    )


@pytest.mark.installed_wheel
def test_eigenvalues_default_to_smallest_algebraic_and_not_nearest_zero():
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    space = nqx.hilbert.U1Hilbert(graph, cutoff=3)
    charge = nqx.operator.prebuilt.wcl.NumberOperator(space, edge=0)
    np.testing.assert_array_equal(nqx.exact.lanczos_ed(charge), [-3.0])
    np.testing.assert_array_equal(
        nqx.exact.lanczos_ed(charge @ charge, k=3), [0.0, 1.0, 1.0]
    )


@pytest.mark.parametrize(
    "matrix,k",
    [
        ([[1]], 1),
        ([[0, -1j], [1j, 0]], 1),
        ([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], 3),
        ([[1, 2, 3], [2, -1, 4], [3, 4, 0]], 3),
        ([[1, 2, 3], [2, -1, 4], [3, 4, 0]], 2),
        ([[2, 1j, 0], [-1j, 2, 0], [0, 0, 2]], 2),
    ],
)
def test_small_and_full_spectrum_fallbacks(matrix, k):
    op = MatrixRows(levels(len(matrix)), matrix=jnp.asarray(matrix))
    _check(
        np.asarray(matrix), nqx.exact.lanczos_ed(op, k=k, compute_eigenvectors=True), k
    )


def test_tiny_and_large_units_preserve_the_spectrum():
    for scale in [1e-20, 1e20]:
        a = jnp.asarray([[0.0, 3.0, 1.0], [3.0, -1.0, 4.0], [1.0, 4.0, 2.0]]) * scale
        op = MatrixRows(levels(), matrix=a)
        values, vectors = nqx.exact.lanczos_ed(op, k=2, compute_eigenvectors=True)
        _check(np.asarray(a, dtype=float) / scale, (values / scale, vectors), 2)
