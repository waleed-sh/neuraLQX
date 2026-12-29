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


"""Site coordinates must be integer indices even for fractional linear forms."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LinearConstraint
from neuralqx.utils.errors import NeuralqxTypeError


class _Site:
    def __index__(self):
        return 2


class _Truncatable:
    def __int__(self):
        return 0


@pytest.mark.parametrize(
    "site",
    [0.75, -0.25, 1.0, np.float32(0.5), "1", True, np.bool_(False), _Truncatable()],
)
def test_non_integer_sites_cannot_silently_select_another_site(site):
    with pytest.raises(NeuralqxTypeError, match="integer indices"):
        LinearConstraint(((0,), (1, site)), ((1,), (1, 1)), (0, 0))
    with pytest.raises(NeuralqxTypeError, match="integer indices"):
        LinearConstraint.sum((site,), 0)


@pytest.mark.jaxjit
def test_index_protocol_preserves_fractional_coefficients_and_targets():
    states = jnp.array([[1, 1, 0], [1, 0, 1], [0, 1, 1]])
    form = LinearConstraint(((np.int32(0), _Site()),), ((0.5, -1),), (0.5,))
    assert form.sites == ((0, 2),)
    assert all(type(site) is int for site in form.sites[0])
    np.testing.assert_array_equal(jax.jit(form)(states), [True, False, False])
    total = LinearConstraint.sum(np.array([1, 2], dtype=np.uint64), 1)
    np.testing.assert_array_equal(jax.jit(total)(states), [True, True, False])


def test_integer_sites_still_obey_hilbert_bounds_without_narrowing(triangle):
    with pytest.raises(ValueError, match="non-negative"):
        LinearConstraint.sum((np.int64(-1),), 0)
    for site in (3, np.uint64(2**32)):
        constraint = LinearConstraint.sum((site,), 0)
        with pytest.raises(IndexError, match="out of range"):
            HomogeneousHilbert(triangle, (0, 1), constraint=constraint)
