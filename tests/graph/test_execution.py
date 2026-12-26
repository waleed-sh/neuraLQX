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


"""Exercise graph-derived Gauss constraints through their numerical consumers."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax

from .reference import oriented_flux_sector


@pytest.mark.integration
@pytest.mark.jaxjit
def test_eager_jit_and_vmap_agree_with_enumerated_flux_sector():
    space, states, allowed = oriented_flux_sector()
    # One independent Gauss relation leaves two free ternary charges.
    assert allowed.sum() == space.dimension == 3**2
    np.testing.assert_array_equal(space.is_valid(states), allowed)
    np.testing.assert_array_equal(jax.vmap(space.is_valid)(states), allowed)
    compiled = jax.jit(space.is_valid)
    np.testing.assert_array_equal(compiled(states), allowed)
    np.testing.assert_array_equal(compiled(states[::-1]), allowed[::-1])
    # A charge of 3 has zero flux modulo 3 but lies outside the local Hilbert space.
    assert not bool(compiled(jnp.array([3, 0, 0], dtype=jnp.int32)))
