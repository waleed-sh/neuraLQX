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

"""Exact coordinate materialisation, including inactive and overlapping moves."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.lowering.coordinate_maps import coordinate_map

from ..reference import homogeneous_space
from .test_kernel_planning import compare_reference
from .test_local_transforms import _plan


def _exchanges(space):
    return (
        s.SymbolicOperatorBuilder(space, "directional exchanges", dtype="complex64")
        .for_each(("i", "j"), over=((0, 1), (2, 1), (1, 2), (1, 1)))
        .where(s.site("i") != s.site("j"))
        .emit(s.swap("i", "j"), matrix_element=1j * s.emitted("i").value + 1)
    )


@pytest.mark.parametrize(
    "basis, dtype", [((-1, 1), np.int8), ((2, 7), np.uint8), ((-17, 91), np.int32)]
)
@pytest.mark.parametrize("dedup", [False, True])
def test_guarded_exchange_maps_each_binary_domain_in_its_actual_dtype(
    basis, dtype, dedup
):
    hi = homogeneous_space(basis, N=3)
    plan = _plan(_exchanges(hi), deduplicate=dedup)
    mapping = coordinate_map(plan, 3, dtype)
    assert mapping is not None and mapping.kind == "xor"
    assert mapping.table.dtype == dtype
    states = np.array(list(product(basis, repeat=3)), dtype=dtype)
    rows = jax.jit(mapping.apply)(jnp.asarray(states))
    for k, branch in enumerate(plan.representatives):
        i, j = ((0, 1), (2, 1), (1, 2), (1, 1))[branch]
        live = states[:, i] != states[:, j]
        expected = states.copy()
        expected[:, [i, j]] = states[:, [j, i]]
        np.testing.assert_array_equal(np.asarray(rows)[live, k], expected[live])
    _, (targets, weights) = compare_reference(
        _exchanges(hi).build(), jnp.asarray(states.reshape((2, 4, 3))), dedup
    )
    source = np.broadcast_to(states.reshape((2, 4, 1, 3)), targets.shape)
    np.testing.assert_array_equal(
        np.asarray(targets)[weights == 0], source[weights == 0]
    )
