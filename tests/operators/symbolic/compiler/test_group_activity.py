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

"""Stable connection packing must preserve cancellations, padding and gradients."""

from dataclasses import replace
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend.mlir.ir import WalkResult

import jax
from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.lowering.activity import Activity
from neuralqx.operator.symbolic.compiler.lowering.activity import group_activity
from neuralqx.operator.symbolic.compiler.lowering.coalescing import _pack_connections
from neuralqx.operator.symbolic.compiler.lowering.coalescing import compact_connections
from neuralqx.operator.symbolic.compiler.lowering.coalescing import connection_indices

from ..reference import spin_space
from ..test_physics import hamiltonian
from .test_kernel_planning import compare_reference
from .test_kernel_planning import planned_kernel
from .test_local_transforms import _plan

_ON, _OFF, _MAY = Activity.NONZERO, Activity.ZERO, Activity.MAYBE


def _host_calls(lowered):
    """Inspect StableHLO operations without matching source paths or function names."""
    calls = []

    def visit(op):
        attrs = op.attributes
        if op.name == "stablehlo.custom_call":
            target = attrs["call_target_name"].value
            if "callback" in target.lower():
                calls.append(target)
        elif "is_host_transfer" in attrs and attrs["is_host_transfer"].value:
            # TPU callbacks use host sends and receives.
            calls.append(op.name)
        return WalkResult.ADVANCE

    lowered.compiler_ir(dialect="stablehlo").operation.walk(visit)
    return calls


def test_host_call_check_ignores_callback_names_and_detects_real_callbacks():
    def callback_free(x):
        return x + 1

    def with_callback(x):
        jax.debug.callback(lambda _: None, x)
        return x + 1

    x = jax.ShapeDtypeStruct((), jnp.int32)
    assert not _host_calls(jax.jit(callback_free).lower(x))
    assert _host_calls(jax.jit(with_callback).lower(x))


@pytest.mark.parametrize("size", [0, 2, 4, 6])
@pytest.mark.parametrize(
    "activity",
    [
        (),
        (_ON,) * 4,
        (_OFF,) * 4,
        (_OFF, _ON, _OFF, _ON),
        (_MAY, _ON, _ON, _ON),
        (_ON, _MAY, _ON, _ON),
        (_ON, _ON, _ON, _MAY),
        (_ON, _OFF, _MAY, _ON),
        (_ON, _MAY, _MAY, _ON),
        (_MAY,) * 4,
    ],
)
def test_selectors_and_rows_agree_with_stable_filter_for_every_live_mask(
    size, activity
):
    domain = {_ON: [1], _OFF: [0], _MAY: [0, 1]}
    combinations = np.asarray(list(product(*(domain[a] for a in activity))), np.int32)
    weights = combinations * np.asarray(
        [1, -2j, 1 + 2j, -3][: len(activity)], np.complex64
    )
    targets = np.arange(1, 1 + len(activity) * 3, dtype=np.int32).reshape(
        len(activity), 3
    )

    def pack(row):
        return (
            connection_indices(row, size, activity),
            *_pack_connections(jnp.asarray(targets), row, size, activity),
        )

    got = jax.jit(jax.vmap(pack))(jnp.asarray(weights))
    expected = np.full((len(weights), size), len(activity), dtype=np.int32)
    for row, values in enumerate(weights):
        live = np.flatnonzero(values)[:size]
        expected[row, : len(live)] = live
    np.testing.assert_array_equal(got[0], expected)
    np.testing.assert_array_equal(got[1], np.pad(targets, ((0, 1), (0, 0)))[expected])
    padded = np.pad(weights, ((0, 0), (0, 1)))
    np.testing.assert_array_equal(got[2], np.take_along_axis(padded, expected, axis=1))


@pytest.mark.parametrize("slot, value", list(product(range(4), [0.0, 3.0])))
def test_one_missing_group_has_the_generic_tangent_and_transpose(slot, value):
    activity = tuple(_MAY if i == slot else _ON for i in range(4))
    weights = jnp.arange(1.0, 5.0).at[slot].set(value)
    targets = jnp.arange(8.0).reshape(4, 2)

    def apply(x, w, *, fixed):
        if fixed:
            return _pack_connections(x, w, 4, activity)
        return compact_connections(x, w)

    def result(fixed):
        def fun(x, w):
            return apply(x, w, fixed=fixed)

        forward = jax.jvp(fun, (targets, weights), (targets + 1, weights + 2))
        _, transpose = jax.vjp(fun, targets, weights)
        return forward, transpose((targets - 1, weights + 1))

    for got, want in zip(
        jax.tree.leaves(result(True)), jax.tree.leaves(result(False)), strict=True
    ):
        np.testing.assert_array_equal(got, want)


def test_one_undecided_diagonal_preserves_packing_without_prefix_or_scatter():
    hi = spin_space(0.5, 3)
    op = hamiltonian(hi, "ising")
    plan, kernel = planned_kernel(op)
    assert group_activity(plan, np.int32, np.complex64) == (_MAY, _ON, _ON, _ON)
    states = jnp.asarray(hi.all_states(), jnp.int32)
    _, (_, weights) = compare_reference(op, states)
    assert set(np.count_nonzero(weights, axis=-1)) == {3, 4}
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        lowered = kernel.lower(states)
        jax.block_until_ready(lowered.compile()(states))
    assert not _host_calls(lowered)
    ir = lowered.as_text().lower()
    for operation in (
        "stablehlo.scatter",
        "cumsum",
        "stablehlo.reduce_window",
    ):
        assert operation not in ir


def test_disjoint_groups_prove_nonzero_without_inferring_cancellation():
    hi = spin_space(0.5, 3)
    i = s.site("i").value
    builder = (
        s.SymbolicOperatorBuilder(hi, "signs", dtype="complex64")
        .globally()
        .emit(matrix_element=2.0)
        .emit(matrix_element=-2.0 * s.source_index(0))
        .for_each_site("i")
        .emit(s.affine("i", scale=-1), matrix_element=-i * i)
        .emit_if(i > 0, s.affine("i", scale=-1), matrix_element=-0.5)
    )
    plan = _plan(builder)
    assert group_activity(plan, np.int32, np.complex64) == (_MAY, _ON, _ON, _ON)
    compare_reference(builder.build(), jnp.asarray(hi.all_states(), jnp.int32))
    assert (
        group_activity(replace(plan, local_states=()), np.int32, np.complex64)
        == (_MAY,) * 4
    )
    assert (
        group_activity(replace(plan, connectivity=None), np.int32, np.complex64) == ()
    )


def test_zero_and_unknown_proofs_are_local_and_do_not_evaluate_device_data():
    hi = spin_space(0.5, 3)
    x = s.source_index(0)
    builder = (
        s.SymbolicOperatorBuilder(hi, "partial", dtype="complex64")
        .globally()
        .emit(matrix_element=x - x)
        .emit(s.affine(0, scale=-1), matrix_element=x + 127)
        .emit(s.affine(1, scale=-1), matrix_element=2j)
        .emit(s.affine(2, scale=-1), matrix_element=(x + 2).sqrt())
    )
    plan = _plan(builder)
    with jax.transfer_guard("disallow_explicit"):
        assert group_activity(plan, np.int8, np.complex64) == (_OFF, _MAY, _ON, _MAY)
        assert group_activity(plan, np.int32, np.complex64) == (_OFF, _ON, _ON, _MAY)
        assert group_activity(plan, np.int32, np.float32) == (_OFF, _ON, _MAY, _MAY)
        assert group_activity(plan, np.int32, np.int32) == ()
    compare_reference(builder.build(), jnp.asarray(hi.all_states(), jnp.int32))


def test_collision_or_unsafe_constant_forces_the_conservative_path():
    hi = spin_space(0.5, 3)
    collision = (
        s.SymbolicOperatorBuilder(hi, "collision")
        .for_each_site("i")
        .emit(s.write("i", 1), matrix_element=1.0)
    )
    assert group_activity(_plan(collision), np.int32, np.float32) == ()
    for v in (1e-40, 1e50):
        op = s.SymbolicOperatorBuilder(hi, "unsafe").globally().emit(matrix_element=v)
        assert group_activity(_plan(op), np.int32, np.float32) == (_MAY,)


@pytest.mark.multidevice
def test_different_holes_on_each_sample_shard_need_no_collective_or_callback():
    from tests.sharding.layouts import check_slices
    from tests.sharding.layouts import place
    from tests.sharding.layouts import work_mesh
    from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE

    n = jax.device_count()
    if n < 2:
        pytest.skip("requires independent sample owners")
    mesh = work_mesh(reverse=True)
    hi = spin_space(0.5, 3)
    op = hamiltonian(hi, "ising").compile()
    host = np.asarray(list(product((-1, 1), repeat=3)), np.int32)
    host = np.repeat(host, n, axis=0)
    inputs = place(host, mesh, mesh.axis_names[0])
    expected_targets = np.broadcast_to(host[:, None, :], (len(host), 4, 3)).copy()
    expected_weights = np.zeros((len(host), 4))
    for row, x in enumerate(host):
        diagonal = 1.3 * x[1] * (x[0] + x[2])
        start = int(diagonal != 0)
        if start:
            expected_weights[row, 0] = diagonal
        for site in range(3):
            expected_targets[row, start + site, site] *= -1
            expected_weights[row, start + site] = -0.7
    lowered = jax.jit(op.get_conn_padded).lower(inputs)
    assert not _host_calls(lowered)
    executable = lowered.compile()
    assert not _COLLECTIVE.findall(executable.as_text())
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        targets, weights = jax.block_until_ready(executable(inputs))
    check_slices(targets, expected_targets, partitions=n)
    check_slices(weights, expected_weights, partitions=n, atol=1e-6, rtol=1e-6)


def test_small_normal_scales_are_proved_without_assuming_subnormals_survive():
    hi = spin_space(0.5, 3)
    x = s.site("i").value
    for coefficient, expected in ((-1e-6, _ON), (1e-41, _MAY)):
        builder = (
            s.SymbolicOperatorBuilder(hi, "scales")
            .for_each_site("i")
            .emit(s.affine("i", scale=-1), matrix_element=coefficient * x)
        )
        assert group_activity(_plan(builder), np.int32, np.float32) == (expected,) * 3


def test_budget_exhaustion_and_unsafe_narrowing_leave_groups_undecided(monkeypatch):
    from neuralqx.operator.symbolic.compiler.lowering import activity

    hi = spin_space(0.5, 3)
    x = s.site("i").value

    def analyse(amplitude):
        plan = _plan(
            s.SymbolicOperatorBuilder(hi, "integer proofs")
            .for_each_site("i")
            .emit(s.affine("i", scale=-1), matrix_element=amplitude)
        )
        return group_activity(plan, np.int32, np.float32)

    assert analyse(1) == (_ON,) * 3
    assert analyse(2**32) == (_MAY,) * 3
    assert analyse(x.abs_()) == (_ON,) * 3
    assert analyse(x.pow(2)) == (_ON,) * 3
    assert analyse(x.pow(3)) == (_MAY,) * 3
    monkeypatch.setattr(activity, "_MAX_WORK", 2)
    assert analyse(x.abs_()) == (_MAY,) * 3
    monkeypatch.setattr(activity, "_MAX_WORK", 1)
    assert analyse(x) == (_MAY,) * 3
    assert analyse(1) == (_ON,) * 3
