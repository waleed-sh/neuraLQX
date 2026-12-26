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


"""Physical rows and connectivity ownership for symbolic, computational and prebuilt operators."""

import numpy as np
import pytest

import jax
from neuralqx.hilbert import SU2Hilbert
from neuralqx.operator import symbolic as s
from neuralqx.operator._connect import _stream_shards
from neuralqx.operator._connect import streamed_connected_components
from neuralqx.operator.prebuilt.su2 import AreaOperator
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from tests.operators.prebuilt.su2.reference import triangle_graph
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import assemble
from tests.operators.reference import matrices
from tests.operators.symbolic.reference import fock_space
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def test_streaming_chunks_stay_on_their_sample_worker():
    mesh = work_mesh(reverse=True)
    labels = np.arange(mesh.size * 11, dtype=np.int32) % 3
    states = place(labels[:, None], mesh, "chains")
    op = matrices()[0].replace(matrix=place(A, mesh))
    options = dict(layout=states.sharding, chunk_size=4)
    compiled = _stream_shards.lower(op, states, **options).compile()
    assert "all-gather(" not in compiled.as_text()
    _stream_shards(op, states, **options)
    # The public entry point should reuse the local program, including
    # when each shard ends with a partially filled chunk.
    with jax.no_tracing():
        targets, weights = streamed_connected_components(op, states, chunk_size=4)
    expected = np.where(A[labels] != 0, np.arange(3), labels[:, None])
    check_slices(targets, expected[..., None], partitions=mesh.size)
    check_slices(weights, A[labels], partitions=mesh.size)


@pytest.mark.parametrize(
    "kind",
    [
        "computational",
        "adjoint",
        "product",
        "sum",
        "symbolic",
        "symbolic-adjoint",
        "area",
        "wilson",
    ],
)
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_local_connectivity_reconstructs_each_global_matrix_row(kind, axis, reverse):
    mesh = work_mesh(reverse)
    if kind in ("area", "wilson"):
        graph = triangle_graph()
        h = SU2Hilbert(graph, two_j_max=3, exact=True)
        basis = np.repeat(np.arange(4)[:, None], 3, axis=1)
        if kind == "wilson":
            op = HolonomyOperator(h, graph.dressed_minimal_loops()[0])
            matrix = np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)
        else:
            op = AreaOperator(h, (0, 1), area_scale=1.0)
            spin = np.arange(4) / 2
            matrix = np.diag(2 * np.sqrt(spin * (spin + 1)))
    elif kind.startswith("symbolic"):
        h = fock_space(3)
        link = h.graph.edges[0]
        n = s.source_index(link)
        op = (
            s.SymbolicOperatorBuilder(h, "lower")
            .globally()
            .where(n < 3)
            .emit(s.shift(link, 1), matrix_element=(n + 1).sqrt())
            .compile()
        )
        matrix = np.diag(np.sqrt(np.arange(1, 4)), 1)
        if kind == "symbolic-adjoint":
            op, matrix = op.adjoint, matrix.T
        basis = np.arange(4)[:, None]
    else:
        a, b, c = matrices()
        op, matrix = {
            "computational": (a, A),
            "adjoint": (a.adjoint, A.conj().T),
            "product": (a @ b, A @ B),
            "sum": (a + 0.5j * c, A + 0.5j * C),
        }[kind]
        basis = np.arange(3)[:, None]
    n = jax.device_count()
    shape = (n, len(basis)) if axis == 0 else (len(basis), n)
    ids = np.random.default_rng(16).permutation(n * len(basis)).reshape(shape) % len(
        basis
    )
    spec = ("chains", None, None) if axis == 0 else (None, "chains", None)
    x = place(basis[ids].astype(np.int32), mesh, *spec)
    with execution(samples=True, operators=True):
        targets, mels = op.get_conn_padded(x)
    for arr in (targets, mels):
        # Both outputs keep the input batch axis sharded and all connection slots local.
        assert arr.sharding.is_equivalent_to(x.sharding, ndim=arr.ndim)
    # Triangle spin-network labels equal the doubled spin on all three links.
    for ts, ws in zip(targets.addressable_shards, mels.addressable_shards, strict=True):
        assert ts.device == ws.device
        ref = matrix[ids[ws.index[:-1]]]
        actual = assemble(ts.data, np.asarray(ws.data), len(basis))
        np.testing.assert_allclose(actual, ref, rtol=2e-6, atol=8e-7)
        if kind in ("area", "wilson"):
            labels = np.asarray(ts.data)[np.asarray(ws.data) != 0]
            np.testing.assert_array_equal(labels, np.repeat(labels[:, :1], 3, axis=1))
