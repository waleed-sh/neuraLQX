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


"""Check compact ragged rows, global owner offsets and neutral padding."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.hilbert import SU2Hilbert
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from neuralqx.vqs.estimators.sharded import prepare_parallel_compact
from neuralqx.vqs.estimators.sharded import prepare_sharded_connections
from tests.operators.prebuilt.su2.reference import triangle_graph
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.sharding.layouts import work_mesh


def check_table_packing():
    """Reverse which workers need twice as many slots without retracing."""
    graph = triangle_graph()
    h = SU2Hilbert(graph, two_j_max=3, exact=True)
    op = HolonomyOperator(h, graph.dressed_minimal_loops()[0], backend="table")
    mesh = work_mesh(reverse=True)
    layout = NamedSharding(mesh, P("chains"))
    block = 256

    def batch(offset):
        labels = (np.arange(mesh.size, dtype=np.int32) + offset) % 2
        states = np.repeat(np.repeat(labels, block)[:, None], 3, axis=1)
        return jax.make_array_from_callback(states.shape, layout, lambda ix: states[ix])

    def check(source, packed):
        xp, mels, owners = packed
        assert xp.shape == (mesh.size * block * 2, 3)
        for src, x, m, rows in zip(
            source.addressable_shards,
            xp.addressable_shards,
            mels.addressable_shards,
            owners.addressable_shards,
            strict=True,
        ):
            start = src.index[0].start or 0
            labels = np.asarray(src.data)[:, 0]
            i, j = np.nonzero(abs(labels[:, None] - np.arange(4)) == 1)
            active = np.asarray(m.data) != 0
            targets = np.asarray(x.data)[active]
            expected = np.column_stack(
                (np.asarray(rows.data)[active] - start, targets[:, 0])
            )
            np.testing.assert_array_equal(
                expected[np.lexsort(expected.T[::-1])], np.stack((i, j), -1)
            )
            np.testing.assert_array_equal(targets, np.repeat(targets[:, :1], 3, axis=1))
            np.testing.assert_allclose(np.asarray(m.data)[active], 1, atol=1e-6)

    first, second = batch(0), batch(1)
    check(first, prepare_parallel_compact(op, first))
    with jax.no_tracing():
        packed = prepare_discrete_connections(
            op, second, operator_streaming=False, operator_streaming_chunk_size=None
        )
    check(second, packed)


def check_compact(empty):
    matrix = np.array([[0, 0, 0], [1 + 2j, 0, 0], [-1j, 3, 1]])
    if empty:
        matrix = 0 * matrix
    n = jax.device_count()
    labels = np.repeat([0, 2], 3 * n)
    source = place_sample_batch(jnp.asarray(labels[:, None], jnp.int32))
    operator = MatrixRows(levels(3), jnp.asarray(matrix))

    def compact(op, local):
        targets, mels = op.get_conn_padded(local)
        owners, slots = jnp.nonzero(mels)
        return targets[owners, slots], mels[owners, slots], owners

    xp, mel, indices = prepare_sharded_connections(operator, source, compact)
    # Pad the partition with no connections to the same capacity as the dense one.
    parts = len(
        {
            (s[0].start, s[0].stop)
            for s in source.sharding.devices_indices_map(source.shape).values()
        }
    )
    capacity = max(
        np.count_nonzero(matrix[chunk]) for chunk in np.array_split(labels, parts)
    )
    assert mel.shape == indices.shape == (capacity * parts,)
    for xs, ws, rs, orig in zip(
        xp.addressable_shards,
        mel.addressable_shards,
        indices.addressable_shards,
        source.addressable_shards,
        strict=True,
    ):
        assert xs.device == ws.device == rs.device == orig.device
        lo = orig.index[0].start or 0
        hi = orig.index[0].stop or len(labels)
        expected = matrix[labels[lo:hi]]
        rows, cols = np.asarray(rs.data), np.asarray(xs.data)[:, 0]
        vals = np.asarray(ws.data)
        active = vals != 0
        assert np.all((rows[active] >= lo) & (rows[active] < hi))
        reconstructed = np.zeros(expected.shape, dtype=complex)
        np.add.at(reconstructed, (rows[active] - lo, cols[active]), vals[active])
        np.testing.assert_array_equal(reconstructed, expected)
