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


"""Reference spectra assembled independently of the ED connectivity path."""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.operators.symbolic.reference import spin_space

import jax
import neuralqx as nqx
from neuralqx.operator import symbolic as s
from neuralqx.operator.prebuilt.su2 import AreaOperator
from neuralqx.operator.prebuilt.wcl import NumberOperator


def _check_eigenpairs(matrix, values, vectors):
    """Compare the spectrum and eigen-equations with the reference basis."""
    assert isinstance(values, jax.Array)
    assert isinstance(vectors, jax.Array)
    assert values.dtype.kind == "f"
    values, vectors = np.asarray(values), np.asarray(vectors)
    assert values.shape == (len(matrix),)
    assert vectors.shape == matrix.shape
    assert np.all(np.diff(values) >= 0)
    tol = 64 * np.finfo(values.dtype).eps
    np.testing.assert_allclose(values, np.linalg.eigvalsh(matrix), atol=tol, rtol=tol)
    np.testing.assert_allclose(matrix @ vectors, vectors * values, atol=tol, rtol=tol)
    np.testing.assert_allclose(
        vectors.conj().T @ vectors, np.eye(len(matrix)), atol=tol
    )


@pytest.mark.parametrize("chunk_size", [1, 5, 64])
def test_ising_rows_with_repeated_diagonal_targets(chunk_size):
    n = 4
    bonds = [(i, (i + 1) % n) for i in range(n)]
    x = s.site("i").value
    operator = (
        s.SymbolicOperatorBuilder(
            spin_space(0.5, n),
            "Ising",
            hermitian=True,
            dtype="float64" if jax.config.x64_enabled else "float32",
        )
        .for_each(("i", "j"), over=bonds)
        .emit(matrix_element=-x * s.site("j").value)
        .for_each_site("i")
        .emit(s.write("i", -x), matrix_element=-0.75)
        .compile(deduplicate_connected_components=False)
    )
    spins = np.array(list(itertools.product((-1, 1), repeat=n)))
    interaction = -np.sum(spins * np.roll(spins, 1, axis=1), axis=1)
    expected = np.diag(interaction.astype(float))
    labels = np.arange(2**n)
    for bit in range(n):
        expected[labels, labels ^ (1 << bit)] = -0.75
    values, vectors = nqx.exact.full_ed(
        operator, compute_eigenvectors=True, chunk_size=chunk_size
    )
    _check_eigenpairs(expected, values, vectors)


def test_complex_projector_preserves_the_complete_zero_eigenspace():
    psi = np.array([1.0, -1.0j, -1.0, 1.0j]) / 2
    projector = np.outer(psi, psi.conj())
    # A numerical Hermitian matrix is valid even without a structural flag.
    operator = MatrixRows(levels(4), matrix=jnp.asarray(projector))
    assert not operator.is_hermitian
    values, vectors = nqx.exact.full_ed(
        operator, compute_eigenvectors=True, chunk_size=3
    )
    _check_eigenpairs(projector, values, vectors)
    assert vectors.dtype == operator.dtype
    null = np.asarray(vectors[:, :3])
    np.testing.assert_allclose(
        null @ null.conj().T,
        np.eye(4) - projector,
        atol=32 * np.finfo(values.dtype).eps,
    )


@pytest.mark.installed_wheel
def test_squared_charge_example_and_eigenvalues_only():
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    charge = NumberOperator(space, edge=0)
    values = nqx.exact.full_ed(charge @ charge)
    assert isinstance(values, jax.Array)
    assert values.dtype == (jnp.float64 if jax.config.x64_enabled else jnp.float32)
    np.testing.assert_array_equal(values, [0, 1, 1])
    energies, vectors = nqx.exact.full_ed(charge @ charge, compute_eigenvectors=True)
    _check_eigenpairs(np.diag([1, 0, 1]), energies, vectors)


def test_su2_area_spectrum_counts_the_vacuum_and_intertwiner_multiplicities():
    space = nqx.hilbert.SU2Hilbert(nqx.graph.K5Graph(), two_j_max=1, exact=True)
    area = AreaOperator(space, tuple(range(space.n_edges)))
    # Each nonzero edge carries j=1/2. Recoupling channels distinguish
    # spin network basis states even when the punctured edges agree.
    counts = np.repeat([0, 3, 4, 5, 6, 7, 10], [1, 10, 15, 12, 30, 40, 32])
    values = nqx.exact.full_ed(area, chunk_size=32)
    np.testing.assert_allclose(
        values, np.sqrt(0.75) * counts, rtol=16 * np.finfo(values.dtype).eps
    )


@pytest.mark.parametrize("element", [0.0, -7.0])
def test_one_dimensional_spectrum(element):
    operator = MatrixRows(levels(1), matrix=jnp.array([[element]]))
    values, vectors = nqx.exact.full_ed(operator, compute_eigenvectors=True)
    _check_eigenpairs(np.array([[element]]), values, vectors)


def _check_device_residency(device):
    with jax.default_device(device):
        matrix = jnp.array([[1.0, -2j], [2j, 1.0]])
        operator = MatrixRows(levels(2), matrix=matrix)
        with (
            jax.transfer_guard_device_to_device("disallow_explicit"),
            jax.transfer_guard_device_to_host("disallow"),
        ):
            values, vectors = nqx.exact.full_ed(
                operator, compute_eigenvectors=True, chunk_size=1
            )
        assert values.devices() == vectors.devices() == {device}
        _check_eigenpairs(np.asarray(matrix), values, vectors)


@pytest.mark.multidevice
def test_dense_solve_stays_on_nondefault_device():
    _check_device_residency(jax.local_devices()[-1])


@pytest.mark.gpu
def test_dense_solve_stays_on_gpu():
    _check_device_residency(jax.local_devices()[0])
