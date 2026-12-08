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


"""Table compaction must preserve every padded connection without a tolerance."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.graph import K5Graph
from neuralqx.hilbert import SU2Hilbert
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2.holonomy import _pack_uniform_table_connections
from neuralqx.operator.prebuilt.su2.holonomy import pack_table_connections
from neuralqx.operator.prebuilt.su2.holonomy import table_amplitudes


@pytest.mark.parametrize("length", [2, 4])
def test_table_compaction_on_other_loop_lengths(length):
    vertices = [(i, i % 2, 0) for i in range(length)]
    graph = Graph(
        [(vertices[i], vertices[(i + 1) % length]) for i in range(length)],
        is_planar=True,
    )
    hilbert = SU2Hilbert(graph, two_j_max=2, exact=False)
    op = HolonomyOperator(hilbert, graph.dressed_minimal_loops()[0], backend="table")
    states = hilbert.random_state(jax.random.key(76), size=19)
    expected_x, expected_m = op.get_conn_padded(states, use_streaming=False)
    mels, count = table_amplitudes((op._kernel,), states, 1.0, (1.0,))
    np.testing.assert_array_equal(mels, expected_m)
    capacity = 1 << (max(int(count), 1) - 1).bit_length()
    x, m, owners = pack_table_connections(
        (op._kernel,), states, mels, count, capacity=capacity
    )
    mask = np.asarray(expected_m) != 0
    active = np.asarray(m) != 0
    np.testing.assert_array_equal(np.asarray(x)[active], np.asarray(expected_x)[mask])
    np.testing.assert_array_equal(np.asarray(m)[active], np.asarray(expected_m)[mask])
    np.testing.assert_array_equal(np.asarray(owners)[active], np.nonzero(mask)[0])
    assert np.asarray(hilbert.is_valid(x)).all()


@pytest.mark.parametrize("cutoff", [1, 2, 3])
def test_table_compaction_preserves_padded_holonomy(cutoff):
    hilbert = SU2Hilbert(K5Graph(), two_j_max=cutoff, exact=False)
    loop = next(iter(hilbert.graph.dressed_minimal_loops()))
    op = HolonomyOperator(hilbert, loop, backend="table")
    states = hilbert.random_state(jax.random.key(36), size=19)
    kernel = op._kernel
    expected_x, expected_m = op.get_conn_padded(states, use_streaming=False)
    mels, count = table_amplitudes((kernel,), states, 1.0, (1.0,))
    np.testing.assert_array_equal(mels, expected_m)
    capacity = 1 << (max(int(count), 1) - 1).bit_length()
    x, m, owners = pack_table_connections(
        (kernel,), states, mels, count, capacity=capacity
    )
    assert np.asarray(hilbert.is_valid(x)).all()
    mask = np.asarray(expected_m) != 0
    actual = np.asarray(m) != 0
    np.testing.assert_array_equal(np.asarray(m)[actual], np.asarray(expected_m)[mask])
    np.testing.assert_array_equal(np.asarray(x)[actual], np.asarray(expected_x)[mask])
    np.testing.assert_array_equal(np.asarray(owners)[actual], np.nonzero(mask)[0])


@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("cutoff", [1, 2])
def test_vertex_table_compaction_and_zero_row(adjoint, cutoff):
    graph = K5Graph(non_planar=True, random_embedding=True, random_embedding_seed=123)
    hilbert = SU2Hilbert(graph, two_j_max=cutoff, exact=False)
    op = EuclideanVertexConstraint(hilbert, 0, backend="table", adjoint_flag=adjoint)
    states = hilbert.random_state(jax.random.key(5), size=17)
    states = jnp.concatenate((states, jnp.zeros((1, hilbert.size), states.dtype)))
    expected_x, expected_m = op.get_conn_padded(states, use_streaming=False)
    x, m, owners = op.get_conn_compact(states)
    assert np.asarray(hilbert.is_valid(x)).all()
    mask = np.asarray(expected_m) != 0
    actual = np.asarray(m) != 0
    np.testing.assert_array_equal(np.asarray(m)[actual], np.asarray(expected_m)[mask])
    np.testing.assert_array_equal(np.asarray(x)[actual], np.asarray(expected_x)[mask])
    np.testing.assert_array_equal(np.asarray(owners)[actual], np.nonzero(mask)[0])


def test_packing_different_vertices_reuses_compilation():
    graph = K5Graph(non_planar=True, random_embedding=True, random_embedding_seed=123)
    hilbert = SU2Hilbert(graph, two_j_max=1, exact=False)
    states = hilbert.random_state(jax.random.key(17), size=32)
    _pack_uniform_table_connections.clear_cache()
    for vertex in range(5):
        op = EuclideanVertexConstraint(
            hilbert, vertex, backend="table", adjoint_flag=True
        )
        values, count = table_amplitudes(
            op._kernels, states, op._coefficient, op._weights
        )
        capacity = states.shape[0] * op.max_conn_size
        x, m, owners = pack_table_connections(
            op._kernels, states, values, count, capacity=capacity
        )
        expected_x, expected_m = op.get_conn_padded(states, use_streaming=False)
        mask = np.asarray(expected_m) != 0
        active = np.asarray(m) != 0
        np.testing.assert_array_equal(
            np.asarray(x)[active], np.asarray(expected_x)[mask]
        )
        np.testing.assert_array_equal(
            np.asarray(m)[active], np.asarray(expected_m)[mask]
        )
        np.testing.assert_array_equal(np.asarray(owners)[active], np.nonzero(mask)[0])
        assert _pack_uniform_table_connections._cache_size() == 1


def test_mixed_loop_lengths_and_empty_packed_batch():
    triangles = [(i, 0, 0) for i in range(3)]
    squares = [(i, 2, 0) for i in range(4)]
    graph = Graph(
        [(triangles[i], triangles[(i + 1) % 3]) for i in range(3)]
        + [(squares[i], squares[(i + 1) % 4]) for i in range(4)],
        is_planar=True,
    )
    hilbert = SU2Hilbert(graph, two_j_max=2, exact=False)
    loops = [
        tuple(
            next(
                index
                for index, edge in enumerate(graph.edges)
                if {edge.start.as_tuple(), edge.end.as_tuple()}
                == {cycle[i], cycle[(i + 1) % len(cycle)]}
            )
            for i in range(len(cycle))
        )
        for cycle in (triangles, squares)
    ]
    operators = [HolonomyOperator(hilbert, loop, backend="table") for loop in loops]
    assert sorted(len(op._kernel.edges) for op in operators) == [3, 4]
    kernels = tuple(op._kernel for op in operators)
    states = hilbert.random_state(jax.random.key(7), size=23)
    expected = [op.get_conn_padded(states, use_streaming=False) for op in operators]
    expected_x = np.concatenate([np.asarray(x) for x, _ in expected], axis=1)
    expected_m = np.concatenate([np.asarray(m) for _, m in expected], axis=1)
    values, count = table_amplitudes(kernels, states, 1.0, (1.0, 1.0))
    capacity = 1 << (max(int(count), 1) - 1).bit_length()
    x, m, owners = pack_table_connections(
        kernels, states, values, count, capacity=capacity
    )
    mask = expected_m != 0
    active = np.asarray(m) != 0
    np.testing.assert_array_equal(np.asarray(x)[active], expected_x[mask])
    np.testing.assert_array_equal(np.asarray(m)[active], expected_m[mask])
    np.testing.assert_array_equal(np.asarray(owners)[active], np.nonzero(mask)[0])
    for subset in (kernels, kernels[:1]):
        width = sum(k.capacity for k in subset)
        x, m, owners = pack_table_connections(
            subset, states, jnp.zeros((len(states), width)), jnp.asarray(0), capacity=1
        )
        np.testing.assert_array_equal(x, states[:1])
        np.testing.assert_array_equal(m, [0])
        np.testing.assert_array_equal(owners, [0])
