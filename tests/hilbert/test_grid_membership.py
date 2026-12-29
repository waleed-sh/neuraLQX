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


"""Floating-point membership across local grids and basis indexing."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.operator.symbolic._hilbert import illegal_local_positions

pytestmark = pytest.mark.jaxjit
_DTYPES = [np.float32, np.float64] if jax.config.x64_enabled else [np.float32]


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("start, step", [(1e5, 1.0), (-1e5, -1.0), (0.0, 1e-12)])
def test_off_grid_states_fail_membership_and_checked_ranking(triangle, dtype, start, step):
    domain = LocalRange(start, step, 3, dtype=dtype)
    space = HomogeneousHilbert(triangle, domain)
    positions = np.array([[-0.25, 0, 0.25], [1, 1.5, 2], [2.25, 3, -1]])
    candidates = (start + positions * step).astype(dtype)
    expected = np.isin(positions, [0, 1, 2])

    np.testing.assert_array_equal(domain.contains(candidates), expected)
    np.testing.assert_array_equal(jax.jit(jax.vmap(domain.contains))(candidates), expected)
    np.testing.assert_array_equal(jax.jit(space.is_valid)(candidates), False)
    for row, mask in zip(candidates, expected, strict=True):
        assert illegal_local_positions(space, row) == tuple(np.flatnonzero(~mask))
    for rank in (space.states_to_numbers, space.states_to_numbers_python):
        with pytest.raises(ValueError, match="outside"):
            rank(candidates, validate=True)


@pytest.mark.parametrize("dtype", _DTYPES)
def test_roundoff_budget_stops_short_of_midpoints_at_large_offsets(dtype):
    # Each step spans exactly four representable intervals at this offset.
    start = 2 ** (np.finfo(dtype).nmant - 2)
    domain = LocalRange(start, 1.0, 3, dtype=dtype)
    values = np.asarray([start, start + 0.5, start + 1, start + 1.5, start + 2], dtype)
    np.testing.assert_array_equal(jax.jit(domain.contains)(values), [1, 0, 1, 0, 1])
    np.testing.assert_array_equal(domain.contains([np.nan, np.inf, -np.inf]), False)


def test_wider_candidates_are_checked_before_rounding_onto_a_label(triangle):
    # Half steps disappear when cast to the grid dtype.
    dtype = np.float32 if jax.config.x64_enabled else np.float16
    start = 2 ** np.finfo(dtype).nmant
    domain = LocalRange(start, 1.0, 3, dtype=dtype)
    space = HomogeneousHilbert(triangle, domain)
    values = jnp.array([start, start + 0.5, start + 1])
    np.testing.assert_array_equal(jax.jit(domain.contains)(values), [True, False, True])
    assert not bool(domain.contains(start + 0.5))
    assert illegal_local_positions(space, np.asarray(values)) == (1,)


def test_integer_candidates_do_not_alias_float32_grid_points(triangle):
    start = 2**25
    domain = LocalRange(start, 4.0, 3, dtype=np.float32)
    values = np.arange(start, start + 9, dtype=np.int32)
    np.testing.assert_array_equal(jax.jit(domain.contains)(values), values % 4 == 0)
    space = HomogeneousHilbert(triangle, domain)
    assert illegal_local_positions(space, values[:3]) == (1, 2)
    above_int32 = LocalRange(2**31, 256.0, 2, dtype=np.float32)
    assert not bool(above_int32.contains(np.int32(2**31 - 1)))


@pytest.mark.parametrize("dtype", _DTYPES)
@pytest.mark.parametrize("direction", [1, -1])
def test_decimal_labels_survive_fused_and_unfused_round_trips(triangle, dtype, direction):
    domain = LocalRange(-0.3 * direction, 0.1 * direction, 7, dtype=dtype)
    space = HomogeneousHilbert(triangle, domain)
    indices = jnp.arange(domain.local_size)
    eager = domain.indices_to_values(indices)
    compiled = jax.jit(domain.indices_to_values)(indices)
    np.testing.assert_array_equal(jax.jit(domain.contains)(eager), True)
    assert not jax.make_jaxpr(domain.contains)(eager).effects
    np.testing.assert_array_equal(domain.contains(compiled), True)
    assert bool(domain.contains(0.0))

    states = jnp.stack([eager, compiled, jnp.zeros_like(eager)], axis=-1)
    assert all(not illegal_local_positions(space, row) for row in np.asarray(states))
    expected = np.arange(7) * (7**2 + 7) + 3
    np.testing.assert_array_equal(space.states_to_numbers(states, validate=True), expected)
    np.testing.assert_array_equal(jax.jit(space.states_to_numbers)(states), expected)
