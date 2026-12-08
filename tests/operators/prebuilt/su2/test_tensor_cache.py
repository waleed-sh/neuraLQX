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


"""Exact single-device storage and reuse of SU(2) tensor rows."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator.prebuilt.su2 import clear_tensor_cache
from neuralqx.operator.prebuilt.su2 import configure_tensor_cache
from neuralqx.operator.prebuilt.su2 import tensor_cache_info
from neuralqx.operator.prebuilt.su2._cache import cached_map
from neuralqx.operator.prebuilt.su2._device_cache.lookup import cached_map_device


@pytest.fixture
def budget():
    previous = tensor_cache_info()["max_bytes"]
    try:
        yield configure_tensor_cache
    finally:
        configure_tensor_cache(max_bytes=previous)


def tensors(keys):
    q = keys[:, 0]
    r = jnp.arange(3)
    values = q[:, None] * (r + 1)
    return {
        "sign": values.astype(jnp.int8),
        "coeff": values.astype(jnp.float32) * (0.5 + 1.25j),
    }


@pytest.mark.parametrize("storage", ["host", "packed-host", "device", "compact-device"])
@pytest.mark.parametrize("columns", [False, True])
def test_cached_tensors_match_fresh_values_for_hits_misses_and_zero_rows(
    storage, columns, budget
):
    budget(max_bytes=4 * 1024**2)
    seen = []

    def evaluate(keys, indices):
        seen.extend(np.unique(np.asarray(keys)).tolist())
        return tensors(keys)

    def lookup(keys, token):
        k = jnp.asarray(keys, jnp.int32)[:, None]
        col = jnp.arange(len(k), dtype=jnp.int32) % 3 if columns else None
        if "device" in storage:
            measured = cached_map_device(
                k,
                evaluate,
                token=token,
                columns=col,
                compact=storage == "compact-device",
            )
        else:
            measured = cached_map(
                k, evaluate, token=token, columns=col, compress=storage == "packed-host"
            )
        expected = tensors(k)
        for key in expected:
            target = (
                expected[key]
                if col is None
                else expected[key][jnp.arange(len(col)), col]
            )
            np.testing.assert_array_equal(measured[key], target)
            assert measured[key].dtype == target.dtype

    lookup([0, 2, 2, 5], "rows")
    first = tensor_cache_info()
    lookup([5, 2, 0, 2, 5], "rows")
    assert tensor_cache_info()["hits"] > first["hits"]
    assert seen.count(2) == 1
    lookup([7, 0, 2], "rows")
    lookup([2], "different convention")
    assert seen.count(2) == 2
    assert tensor_cache_info()["bytes"] <= 4 * 1024**2
    clear_tensor_cache()
    assert tensor_cache_info()["entries"] == 0


@pytest.mark.parametrize("budget_size", [0, 2048, 20000])
def test_a_budget_limits_storage_without_dropping_matrix_elements(budget_size, budget):
    budget(max_bytes=budget_size)
    q = jnp.arange(67, dtype=jnp.int32)[:, None]
    for labels in (q, q[::-1], q[:3]):
        got = cached_map_device(labels, lambda k, i: tensors(k), token="eviction")
        np.testing.assert_array_equal(got["coeff"], tensors(labels)["coeff"])
        assert tensor_cache_info()["bytes"] <= budget_size


def test_invalid_and_nonfinite_results_do_not_poison_later_rows(budget):
    for invalid in [True, -1, 2.5]:
        with pytest.raises(ValueError):
            budget(max_bytes=invalid)
    budget(max_bytes=2**17)
    keys = jnp.arange(3)[:, None]
    bad = cached_map_device(
        keys, lambda k, i: jnp.full(k.shape, jnp.nan), token="failed"
    )
    assert np.isnan(bad).all()
    assert tensor_cache_info()["entries"] == 0
    good = cached_map_device(keys, lambda k, i: k + 2, token="failed")
    np.testing.assert_array_equal(good, keys + 2)
