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


"""An explicit local basis must remain invertible in its storage dtype."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.utils.errors import NeuralqxValueError


@pytest.mark.parametrize(
    "values,dtype",
    [
        ((0, 0, 1), None),
        ((-0.0, 0.0), None),
        ((1.0, 1.0 + 2**-30), None),
        ((2**24, 2**24 + 1), np.float32),
        ((1.25, 1.75), np.int32),
    ],
)
def test_duplicate_labels_after_storage_conversion_are_rejected(values, dtype):
    with pytest.raises(NeuralqxValueError, match="distinct"):
        ExplicitLocalSpace(values, dtype=dtype)


def test_basis_uniqueness_uses_the_effective_jax_dtype():
    labels = (2**24, 2**24 + 1)
    with jax.enable_x64(False), pytest.raises(NeuralqxValueError, match="float32"):
        ExplicitLocalSpace(labels, dtype=np.float64)
    with jax.enable_x64(True):
        local = ExplicitLocalSpace(labels, dtype=np.float64)
        np.testing.assert_array_equal(local.values_to_indices(local.all_values()), [0, 1])


def test_non_scalar_and_non_reflexive_labels_cannot_define_a_basis():
    with pytest.raises(NeuralqxValueError, match="scalar"):
        ExplicitLocalSpace(((0, 1), (2, 3)))
    with pytest.raises(NeuralqxValueError, match="NaN"):
        ExplicitLocalSpace((0.0, np.nan))
    with pytest.raises(NeuralqxValueError, match="int32"):
        ExplicitLocalSpace((0, 2**128), dtype=np.int32)


@pytest.mark.jaxjit
def test_distinct_adjacent_float_labels_keep_declared_order_and_round_trip(triangle):
    labels = (np.nextafter(np.float32(4), np.float32(5)), -2.0, 4.0)
    with jax.transfer_guard("disallow"):
        local = ExplicitLocalSpace(labels, dtype=np.float32)
    assert local.values == labels
    np.testing.assert_array_equal(local.all_values(), labels)
    space = HomogeneousHilbert(triangle, local)
    numbers = jnp.arange(27).reshape(3, 9)
    states = jax.jit(space.numbers_to_states)(numbers)
    np.testing.assert_array_equal(jax.jit(space.states_to_numbers)(states), numbers)
    np.testing.assert_array_equal(space.states_to_numbers(states, validate=True), numbers)
