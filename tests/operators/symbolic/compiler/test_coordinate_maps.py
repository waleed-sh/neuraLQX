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

from dataclasses import replace
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import symbolic as s
from neuralqx.operator.computational import estimator_operator
from neuralqx.operator.symbolic.compiler.lowering.coordinate_maps import coordinate_map

from ..reference import fock_space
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


@pytest.mark.parametrize(
    "method, expected",
    [("add", [1, 2]), ("replace", [0, 0, 0]), ("unary", [1, 2, 0])],
)
def test_class_wide_maps_are_simultaneous_and_preserve_unwritten_sites(
    method, expected
):
    hi = fock_space(2, N=2)
    update = {
        "add": s.shift(0, 1),
        "replace": s.write(0, 0),
        "unary": s.shift_mod(0, 1),
    }[method]
    builder = s.SymbolicOperatorBuilder(hi, method).globally()
    if method == "add":
        builder.emit_if(s.source_index(0) < 2, update, matrix_element=1)
    else:
        builder.emit(update, matrix_element=1)
    mapping = coordinate_map(_plan(builder, deduplicate=False), 2, np.int32)
    assert mapping is not None and mapping.kind == method
    states = np.array(list(product(range(3), repeat=2)), np.int32)
    actual = jax.jit(mapping.apply)(jnp.asarray(states))
    live = states[:, 0] < len(expected)
    np.testing.assert_array_equal(
        np.asarray(actual)[live, 0, 0], np.take(expected, states[live, 0])
    )
    np.testing.assert_array_equal(actual[:, 0, 1], states[:, 1])
    compare_reference(builder.build(), jnp.asarray(states), dedup=False)


def test_incomplete_or_incompatible_proofs_leave_the_original_schedule_available():
    hi = fock_space(2, N=2)
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "budget")
        .for_each_site("i")
        .emit(s.shift_mod("i", 1), matrix_element=1)
    )
    assert coordinate_map(plan, 2, np.float32) is None
    assert coordinate_map(replace(plan, dense_table_limit=3), 2, np.int32) is None
    assert coordinate_map(replace(plan, local_states=()), 2, np.int32) is None
    for update in (s.swap(0, 1), s.write(s.source_index(0), 0)):
        unknown = _plan(
            s.SymbolicOperatorBuilder(hi, "unresolved")
            .globally()
            .emit(update, matrix_element=1)
        )
        assert coordinate_map(unknown, 2, np.int32) is None


def test_dynamic_collisions_including_cancellation_keep_original_first_occurrence():
    hi = fock_space(1, N=3)
    builder = (
        s.SymbolicOperatorBuilder(hi, "collision")
        .for_each_site("i")
        .emit(s.write("i", 0), matrix_element=1)
        .globally()
        .emit(matrix_element=-2)
    )
    plan = _plan(builder)
    assert plan.connectivity.collision_components
    assert coordinate_map(plan, 3, np.int32) is None
    compare_reference(builder.build(), jnp.asarray(hi.all_states(), jnp.int32))


def test_guarded_map_does_not_scatter_or_transfer_samples_in_the_estimator():
    hi = homogeneous_space((2, 7), N=4)
    op = (
        s.SymbolicOperatorBuilder(hi, "neighbour exchange")
        .for_each(("i", "j"), over=((0, 1), (1, 2), (2, 3)))
        .where(s.site("i") != s.site("j"))
        .emit(s.swap("i", "j"), matrix_element=1.0)
        .compile()
    )
    view = estimator_operator(op)
    assert view is not op
    x = jnp.asarray(hi.all_states(), jnp.int32)
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        lowered = jax.jit(view.get_conn_padded).lower(x)
        rows = jax.block_until_ready(lowered.compile()(x))
    ir = lowered.as_text().lower()
    assert "stablehlo.xor" in ir
    assert "stablehlo.scatter" not in ir
    assert "callback" not in ir
    assert rows[0].shape == (16, 3, 4)


@pytest.mark.multidevice
def test_mask_is_local_to_each_sample_owner_with_distinct_inactive_rows():
    from tests.sharding.layouts import check_slices
    from tests.sharding.layouts import place
    from tests.sharding.layouts import work_mesh
    from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE

    n = jax.device_count()
    if n < 2:
        pytest.skip("requires independent sample owners")
    mesh = work_mesh(reverse=True)
    hi = homogeneous_space((-17, 91), N=4)
    edges = ((0, 1), (1, 2), (2, 3), (3, 0))
    op = (
        s.SymbolicOperatorBuilder(hi, "periodic exchange")
        .for_each(("i", "j"), over=edges)
        .where(s.site("i") != s.site("j"))
        .emit(s.swap("i", "j"), matrix_element=0.25)
        .compile()
    )
    view = estimator_operator(op)
    assert view is not op
    host = np.repeat(np.array(list(product((-17, 91), repeat=4)), np.int32), n, axis=0)
    inputs = place(host, mesh, mesh.axis_names[0])
    expected = np.tile(host[:, None, :], (1, 4, 1))
    for k, (i, j) in enumerate(edges):
        expected[:, k, [i, j]] = host[:, [j, i]]
    executable = jax.jit(view.get_conn_padded).lower(inputs).compile()
    assert not _COLLECTIVE.findall(executable.as_text())
    assert "callback" not in executable.as_text().lower()
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        targets, weights = jax.block_until_ready(executable(inputs))
    check_slices(targets, expected, partitions=n)
    check_slices(weights, 0.25 * (host != np.roll(host, -1, axis=-1)), partitions=n)


def test_distinct_replacement_literals_keep_zero_writes_in_the_right_group():
    hi = fock_space(2, N=2)
    builder = (
        s.SymbolicOperatorBuilder(hi, "literals")
        .globally()
        .emit(s.write(0, 0), matrix_element=1.0)
        .emit(s.write(1, 2), matrix_element=-1.0)
    )
    mapping = coordinate_map(_plan(builder, deduplicate=False), 2, np.int32)
    assert mapping.kind == "replace"
    states = np.array(list(product(range(3), repeat=2)), np.int32)
    _, (targets, _) = compare_reference(
        builder.build(), jnp.asarray(states), dedup=False
    )
    expected = np.tile(states[:, None, :], (1, 2, 1))
    expected[:, 0, 0] = 0
    expected[:, 1, 1] = 2
    np.testing.assert_array_equal(targets, expected)


def test_controlled_and_modular_writes_can_share_one_small_unary_map():
    hi = fock_space(2, N=2)
    conditional = s.Update.cond(
        s.source_index(1) < 2, if_true=s.shift(1, 1), if_false=s.write(1, 0)
    )
    builder = (
        s.SymbolicOperatorBuilder(hi, "same map")
        .globally()
        .emit(s.shift_mod(0, 1), matrix_element=0.25)
        .emit(conditional, matrix_element=0.75)
    )
    plan = _plan(builder, deduplicate=False)
    assert coordinate_map(plan, 2, np.int32).kind == "unary"
    states = np.array(list(product(range(3), repeat=2)), np.int32)
    _, (targets, _) = compare_reference(
        builder.build(), jnp.asarray(states), dedup=False
    )
    expected = (states[:, None, :] + np.eye(2, dtype=np.int32)) % 3
    np.testing.assert_array_equal(targets, expected)
