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


"""Global statistics and reshardable checkpoint leaves on every workload layout."""

import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.utils.frameworks.transfer import transfer_parameter_tree
from neuralqx.utils.io.serialization import load_pytree
from neuralqx.utils.io.serialization import save_pytree
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import work_mesh
from tests.sharding.nn.expectations import MODE_IDS
from tests.sharding.nn.expectations import MODES
from tests.sharding.nn.expectations import mode_context

from .checkpoint import check_state_checkpoint
from .layouts import check_moments

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def check(mode, path):
    raw, x = check_moments(mode)
    save_pytree(path, {"obs": x})
    layout = NamedSharding(work_mesh(reverse=True), P(None, None, "chains"))
    target = jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=layout)
    restored = load_pytree(path, {"obs": target})["obs"]
    assert restored.sharding.is_equivalent_to(layout, 3)
    transferred = transfer_parameter_tree(x, restored)
    assert transferred.sharding.is_equivalent_to(layout, 3)
    for shard in transferred.addressable_shards:
        np.testing.assert_array_equal(shard.data, raw[shard.index])
    for shard in restored.addressable_shards:
        np.testing.assert_array_equal(shard.data, raw[shard.index])


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_global_moments_and_resharded_snapshot(mode, tmp_path):
    with mode_context(mode):
        check(mode, tmp_path / "state.nqx")
        check_state_checkpoint(tmp_path / "wave.nqx")


def test_all_three_axes_preserve_population_statistics_and_array_ownership(tmp_path):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor groups")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        check((True, True, True), tmp_path / "three.nqx")
        check_state_checkpoint(tmp_path / "three-wave.nqx")


def test_explicit_draw_axis_keeps_whole_chains_for_eager_and_compiled_statistics():
    from neuralqx.utils.stats import online_statistics
    from neuralqx.utils.stats import statistics
    from neuralqx.utils.stats.shape import as_chain_matrix
    from tests.utils.test_statistics import check_stats

    n = jax.device_count()
    mesh = jax.make_mesh((n,), ("draws",), axis_types=(jax.sharding.AxisType.Explicit,))
    for chains in (n, n + 1):
        raw = np.arange(chains * 3 * n, dtype=np.float64).reshape(chains, 3 * n) % 13
        x = jax.device_put(raw, NamedSharding(mesh, P(None, "draws")))
        matrix = jax.jit(as_chain_matrix)(x)
        check_slices(matrix, raw, partitions=n if chains == n else 1)
        check_stats(statistics(x), raw, split=True)
        check_stats(jax.jit(statistics)(x), raw, split=True)
        check_stats(online_statistics(x).to_stats(), raw, split=False)
