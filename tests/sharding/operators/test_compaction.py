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


"""Variable connectivity per device and identical data for tensor replicas."""

import numpy as np
import pytest

import jax
from neuralqx.graph import K5Graph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

from .compact import check_compact
from .compact import check_table_packing

pytestmark = pytest.mark.multidevice


@pytest.mark.jaxjit
def test_table_counts_and_packing_reuse_a_common_capacity():
    with execution():
        check_table_packing()


@pytest.mark.jaxjit
@pytest.mark.parametrize("cutoff", [1, 2])
def test_packed_vertex_keeps_the_order_and_weight_of_every_transition(cutoff):
    graph = K5Graph(non_planar=True, random_embedding=True, random_embedding_seed=123)
    h = SU2Hilbert(graph, two_j_max=cutoff, exact=False)
    op = EuclideanVertexConstraint(h, 0, backend="table", adjoint_flag=True)
    mesh = work_mesh(reverse=True)
    with execution(samples=False):
        size = max(4, (512 + op.max_conn_size - 1) // op.max_conn_size)
        states = h.random_state(jax.random.key(42), size=mesh.size * size)
        states = states.at[:size].set(0)
        xp, m = op.get_conn_padded(states, use_streaming=False)
    with execution():
        targets, weights, owners = prepare_discrete_connections(
            op,
            place(states, mesh, "chains"),
            operator_streaming=False,
            operator_streaming_chunk_size=None,
        )
    expected = np.asarray(m) != 0
    active = np.asarray(weights) != 0
    np.testing.assert_array_equal(np.asarray(owners)[active], np.nonzero(expected)[0])
    np.testing.assert_array_equal(np.asarray(targets)[active], np.asarray(xp)[expected])
    np.testing.assert_allclose(
        np.asarray(weights)[active], np.asarray(m)[expected], atol=1e-7
    )


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("empty", [False, True])
def test_compact_owners_reconstruct_all_unpadded_rows(tensor, empty):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_compact(empty)
