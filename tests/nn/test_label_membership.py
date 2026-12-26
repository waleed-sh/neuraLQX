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


"""The alphabet represents physical values across mixed integer and floating query dtypes."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.nn import AutoregressiveRNN
from tests.nn.reference import adjacent_label_rnn
from tests.nn.reference import check_adjacent_label_connections

MIXED_LABELS = [
    (np.int32, [16777217, 16777223], np.float32, [16777216, 16777218, 16777224]),
    (
        np.int32,
        [16777216, 16777217, 16777223],
        np.float32,
        [16777216, 16777220, 16777224],
    ),
    (
        np.float32,
        [16777216, 16777220],
        np.int32,
        [16777216, 16777217, 16777218, 16777220],
    ),
    (np.float32, [0, 2**31], np.int32, [-(2**31), 0, 2**31 - 2, 2**31 - 1]),
    (
        np.int32,
        [-(2**31), 0, 2**31 - 1],
        np.float32,
        [-(2**31), 0, 1.5, 2**31, np.inf, -np.inf],
    ),
    (np.int8, [-1, 0, 1], np.uint8, [0, 1, 128, 255]),
    (np.uint8, [0, 2, 255], np.int8, [-2, -1, 0, 2, 127]),
    (np.int32, [-(2**31), 0, 2**31 - 1], np.float16, [0, np.inf, -np.inf, np.nan]),
    (np.float16, [1, 32, 1024], np.int32, [1, 32, 1024, 100000]),
    (np.int32, [0, 1], np.bool_, [False, True]),
    (np.int32, [-1, 0, 1], np.complex64, [1 + 0j, 1 + 0.25j, 0j, -1j]),
    pytest.param(
        np.float64,
        [2**53, 2**53 + 4],
        np.int64,
        [2**53, 2**53 + 1, 2**53 + 3, 2**53 + 4],
        marks=pytest.mark.skipif(
            not jax.config.x64_enabled, reason="requires native 64-bit inputs"
        ),
        id="double-precision-integer-boundary",
    ),
]


@pytest.mark.parametrize("storage,labels,query,values", MIXED_LABELS)
def test_mixed_dtype_membership_matches_exact_scalar_equality(
    storage, labels, query, values
):
    alphabet = np.asarray(labels, dtype=storage)
    queries = np.asarray(values, dtype=query)
    m = AutoregressiveRNN(2, 4, local_states=alphabet, rngs=217)
    x = np.stack((queries, queries), axis=-1)
    logs = np.asarray(jax.jit(m.__call__)(x))
    # Python int/float equality compares their mathematical values, including
    # integers beyond a float mantissa and signed/unsigned endpoints.
    accepted = np.array([v.item() in alphabet.tolist() for v in queries], dtype=bool)
    np.testing.assert_array_equal(np.isfinite(logs.real), accepted)
    np.testing.assert_array_equal(np.isneginf(logs.real), ~accepted)
    if np.any(accepted):
        typed = x[accepted].real.astype(storage)
        np.testing.assert_allclose(logs[accepted], m(jnp.asarray(typed)), atol=2e-7)


@pytest.mark.jaxjit
@pytest.mark.parametrize("floating_sources", [False, True])
@pytest.mark.parametrize("chunk", [None, 1, 3])
def test_mixed_dtype_cached_prefix_preserves_amplitudes_and_derivatives(
    floating_sources, chunk
):
    check_adjacent_label_connections(adjacent_label_rnn(), floating_sources, chunk)
