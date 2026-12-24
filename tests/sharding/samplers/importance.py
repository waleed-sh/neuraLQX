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


"""Independent directed transport, normalization and sample score on sharded batches."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.sampler import OperatorBlur
from neuralqx.sampler.importance.blur import blur_operators
from neuralqx.sampler.importance.blur import blur_samples
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.samplers.importance.test_transport import DIRECTED
from tests.samplers.importance.test_transport import LOGS
from tests.samplers.importance.test_transport import PHASE
from tests.samplers.importance.test_transport import CompactRows
from tests.samplers.importance.test_transport import DegreeRows
from tests.samplers.importance.test_transport import transport
from tests.samplers.reference import assert_frequencies
from tests.samplers.reference import log_table_values


def check_blur(kind, tensor):
    n = jax.device_count() // tensor
    count = 192
    # Different means on different partitions make local-only score centering observable.
    labels = np.array(
        [np.tile([0, 1, 2, 3, r % 4, r % 4], count) for r in range(n)], dtype=np.int32
    )
    source = place_sample_batch(jnp.asarray(labels[..., None]))
    cls = {"padded": MatrixRows, "compact": CompactRows, "degree": DegreeRows}[kind]
    op = cls(levels(4), jnp.asarray(DIRECTED))
    spec = OperatorBlur(op, probability=0.63, chunk_size=128)
    table = jnp.asarray(LOGS + 1j * PHASE)
    if tensor > 1:
        mesh = tensor_mesh()
        table = jax.device_put(table, NamedSharding(mesh, P(mesh.axis_names[-1])))
    arguments = (
        spec,
        blur_operators(spec, op.hilbert),
        log_table_values,
        table,
        source,
        1.3,
        jax.random.key(211),
        None,
    )
    result, density, score = blur_samples(*arguments)
    if kind == "padded" and tensor == 1:
        with jax.no_tracing():
            replay = blur_samples(*arguments)
        for expected, actual in zip((result, density, score), replay, strict=True):
            for a, b in zip(
                expected.addressable_shards, actual.addressable_shards, strict=True
            ):
                np.testing.assert_array_equal(a.data, b.data)
    q = transport(DIRECTED, 0.63)
    measure = np.exp(1.3 * LOGS) @ q
    deriv = (np.exp(1.3 * LOGS) * LOGS) @ q / measure - LOGS[labels].mean()
    assert result.shape == source.shape and density.shape == score.shape == labels.shape
    for ys, ds, ss in zip(
        result.addressable_shards,
        density.addressable_shards,
        score.addressable_shards,
        strict=True,
    ):
        y = np.asarray(ys.data)[..., 0]
        original = labels[ys.index[:-1]]
        counts = np.bincount((4 * original + y).ravel(), minlength=16).reshape(4, 4)
        for i in range(4):
            assert_frequencies(counts[i], np.sum(original == i), q[i])
        np.testing.assert_allclose(ds.data, np.log(measure)[y], atol=3e-6)
        np.testing.assert_allclose(ss.data, deriv[y], atol=3e-6)
