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

"""Static index maps must preserve both lane order and repeated sensitivities."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator.symbolic.compiler.lowering.access import _MAX_CELLS
from neuralqx.operator.symbolic.compiler.lowering.access import access_pattern
from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import _static_take


@pytest.mark.parametrize(
    "ids",
    [
        (0, 1, 2, 3, 4, 5),
        (1, 2, 3),
        (0, 2, 4),
        (5, 3, 1),
        (5, 4, 3, 2, 1, 0),
        (4, 5, 0, 1, 2, 3),
        (1, 0, 5, 4, 3, 2),
        (3, 3, 3, 3),
        (5,),
        (2, 2, 0, 0, 2, 2, 0, 0),
        (1, 3, 5, 1, 3, 5),
        (4, 3, 2, 1, 0, 5) * 2,
    ],
)
def test_regular_maps_have_no_indexed_read_and_the_same_transpose(ids):
    indices = np.array(ids, dtype=np.int32)
    pattern = access_pattern(indices, 6)
    assert pattern is not None
    x = jnp.arange(6, dtype=jnp.float32)
    cotangent = jnp.arange(len(ids), dtype=x.dtype) - 1
    lowered = jax.jit(pattern.read).lower(x)
    assert "stablehlo.gather" not in lowered.as_text()
    actual, backward = jax.vjp(pattern.read, x)
    np.testing.assert_array_equal(actual, np.arange(6)[indices])
    np.testing.assert_array_equal(
        backward(cotangent)[0], np.bincount(indices, weights=cotangent, minlength=6)
    )


def test_every_accepted_small_binding_reconstructs_the_complete_column():
    # The reference here is pure host indexing, independent of the JAX lowering.
    source = np.arange(4)
    for length in range(1, 7):
        for row in product(source, repeat=length):
            pattern = access_pattern(np.array(row), 4)
            if pattern is None:
                continue
            block = source[pattern.start : pattern.stop : pattern.stride]
            if pattern.reverse:
                block = block[::-1]
            block = np.roll(block, -pattern.rotate)
            mapped = np.tile(np.repeat(block, pattern.repeats), pattern.copies)
            assert tuple(mapped) == row


def test_reject_truncated_runs_out_of_bounds_and_inexact_repetition():
    for ids in (
        (),
        (-1, 0),
        (0, 4),
        (0, 0, 1, 2),
        (1, 2, 1),
        (1, 2, 1, 3),
        (0, 2, 1, 3),
    ):
        assert access_pattern(np.asarray(ids), 4) is None
    assert access_pattern(np.zeros(_MAX_CELLS + 1, np.int32), 4) is None
    assert access_pattern(np.array([1.5, 2.5]), 4) is None
    assert access_pattern(np.array([[0, 1], [2, 3]]), 4) is None


@pytest.mark.parametrize(
    "ids",
    [[[3, 2], [1, 0]], [[0, 2], [0, 2]], [[3, 0], [1, 2]], [[1, 3], [2, 0]], [[]]],
)
def test_restore_preserves_group_shape_and_type(ids):
    ids = np.asarray(ids, np.int32)
    weights = jnp.arange(4, dtype=jnp.float32) * (1 + 2j)
    actual = jax.jit(lambda w: _static_take(w, ids))(weights)
    np.testing.assert_array_equal(actual, np.asarray(weights)[ids])
    assert actual.dtype == weights.dtype


def test_avoid_nonlocal_rotation_temporaries_without_disabling_slices():
    short = access_pattern(np.roll(np.arange(8), -1), 8)
    assert short.use_view()
    assert not short.use_view(guarded=True)
    assert not access_pattern(np.roll(np.arange(256), 1), 256).use_view()
    assert not access_pattern(np.tile(np.roll(np.arange(8), 1), 32), 8).use_view()
    assert access_pattern(np.arange(0, 512, 2), 512).use_view(guarded=True)
