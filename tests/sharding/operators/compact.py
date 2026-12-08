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
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.vqs.estimators.sharded import prepare_sharded_connections
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels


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
