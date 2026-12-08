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


"""Partitioned recoupling, volume quadrature, and Euclidean constraint row actions."""

from itertools import product

import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import SU2PeterWeylHilbert
from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
from tests.operators.prebuilt.su2.reference import cg
from tests.operators.prebuilt.su2.reference import magnetic_basis
from tests.operators.prebuilt.su2.reference import magnetic_density
from tests.operators.prebuilt.su2.reference import magnetic_sqrt
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def check_matrix_rows(operator, basis, matrix, reverse):
    n = jax.device_count()
    rng = np.random.default_rng(128)
    row_ids = np.concatenate([rng.permutation(len(basis)) for _ in range(n)])
    x = place(basis[row_ids], work_mesh(reverse), "chains", None)
    lookup = {tuple(state): i for i, state in enumerate(basis)}
    with execution(operators=True):
        targets, mels = operator.get_conn_padded(x, use_streaming=False)
    for array in (targets, mels):
        assert array.sharding.is_equivalent_to(x.sharding, array.ndim)
    for ts, ws in zip(targets.addressable_shards, mels.addressable_shards, strict=True):
        assert ts.device == ws.device
        expected = matrix[row_ids[ws.index[0]]]
        actual = np.zeros(expected.shape, dtype=complex)
        values, states = np.asarray(ws.data), np.asarray(ts.data)
        for i, k in zip(*np.nonzero(values), strict=True):
            actual[i, lookup[tuple(states[i, k])]] += values[i, k]
        np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=2e-6)


@pytest.mark.parametrize("a,b", product((-1, 1), repeat=2))
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.installed_wheel
def test_open_holonomy_matches_the_normalized_peter_weyl_product(a, b, adjoint):
    graph = Graph([((0, 0, 0), (1, 0, 0))])
    cutoff = 3
    h = SU2PeterWeylHilbert(graph, two_j_max=cutoff)
    labels = [
        (j, m, n)
        for j in range(cutoff + 1)
        for m in range(-j, j + 1, 2)
        for n in range(-j, j + 1, 2)
    ]
    rows = {state: i for i, state in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)))
    for i, (j, m, n) in enumerate(labels):
        for k in (j - 1, j + 1):
            bra = (k, m + a, n + b)
            if bra in rows:
                matrix[rows[bra], i] = (
                    np.sqrt((j + 1) / (k + 1))
                    * cg(j, m, 1, a, k, m + a)
                    * cg(j, n, 1, b, k, n + b)
                )
    op = EdgeHolonomyOperator(h, 0, two_a=a, two_b=b)
    basis = np.arange(len(labels), dtype=np.int32)[:, None]
    check_matrix_rows(
        op.adjoint if adjoint else op, basis, matrix.T if adjoint else matrix, adjoint
    )


@pytest.mark.parametrize("spin", [1, 2])
@pytest.mark.parametrize("method", ["spectral", "srq"])
def test_volume_on_distinct_coefficient_vectors_matches_magnetic_space(spin, method):
    spins, triples = (spin,) * 4, ((0, 1, 2, 1),)
    _, basis = magnetic_basis(spins)
    q = basis.T @ magnetic_density(spins, triples) @ basis
    root = magnetic_sqrt(q)
    rng = np.random.default_rng(803)
    n = jax.device_count()
    shape = (3 * n, root.shape[0])
    vectors = rng.normal(size=shape) + 1j * rng.normal(size=shape)
    vectors[::3] = 0
    eig, modes = np.linalg.eigh(q)
    if np.min(abs(eig)) < 1e-13:
        vectors[1::3] = modes[:, np.argmin(abs(eig))]
    op = VertexVolumeAction(spins, triples, method=method, order=128, maxiter=64)
    x = place(vectors, work_mesh(method == "srq"), "chains", None)
    values, residuals = jax.jit(
        jax.vmap(op.apply), out_shardings=(x.sharding, x.sharding)
    )(x)
    check_slices(values, vectors @ root.T, partitions=n, atol=6e-6, rtol=1e-5)
    assert residuals.shape == (len(vectors), 257 if method == "srq" else 0)
    if method == "srq":
        for shard in residuals.addressable_shards:
            assert np.max(np.abs(shard.data)) < 6e-6


@pytest.fixture(scope="module")
def intersecting_triangles():
    a, b, c, d, e = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1)
    g = Graph([(a, b), (b, c), (c, a), (a, d), (d, e), (e, a)], is_planar=False)
    v = next(v for v in g.vertices if len(g.edges_at(v)) == 4)
    h = SU2Hilbert(g, two_j_max=1, exact=True)
    table = EuclideanVertexConstraint(h, v, backend="table", volume_method="spectral")
    return h, v, np.asarray(h.all_states()), np.asarray(table.to_dense())


@pytest.mark.parametrize("adjoint", [False, True])
def test_euclidean_constraint_assembles_every_local_fusion_channel(
    intersecting_triangles, adjoint
):
    h, v, basis, reference = intersecting_triangles
    assert np.max(abs(reference)) > 1e-3
    op = EuclideanVertexConstraint(
        h,
        v,
        backend="sector",
        volume_method="srq",
        srq_order=128,
        srq_maxiter=64,
        adjoint_flag=adjoint,
    )
    check_matrix_rows(op, basis, reference.conj().T if adjoint else reference, adjoint)
