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

"""Public symbolic rows selected before constructing connected states."""

from dataclasses import replace
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.lowering import kernel_lowerer as lowering
from neuralqx.operator.symbolic.compiler.lowering.coalescing import compact_connections
from neuralqx.operator.symbolic.compiler.lowering.coordinate_maps import CoordinateMap

from ..reference import fock_space
from ..reference import homogeneous_space
from ..reference import spin_space
from ..test_physics import hamiltonian
from .test_kernel_planning import compare_reference
from .test_kernel_planning import planned_kernel
from .test_local_transforms import _plan

pytestmark = pytest.mark.jaxjit

_EDGES = ((2, 0), (3, 1), (0, 3), (1, 2))


def _exchange():
    # The second term cancels the first only for the orientation (2, 7).
    # Read the emitted coordinates so that selecting on the source weight
    # or before reduction gives the wrong answer.
    hi = homogeneous_space((2, 7), N=4)
    return (
        s.SymbolicOperatorBuilder(hi, "directed", dtype="complex64")
        .globally()
        .emit(matrix_element=s.source_index(0) - 2.0)
        .for_each(("i", "j"), over=_EDGES)
        .where(s.site("i") != s.site("j"))
        .emit(
            s.swap("i", "j"),
            matrix_element=s.emitted("i").value + 1j * s.emitted("j").value,
        )
        .emit(s.swap("i", "j"), matrix_element=-7 - 2j)
    )


def _expected(states):
    rows = np.zeros((len(states), 5, 4), dtype=states.dtype)
    weights = np.zeros((len(states), 5), np.complex64)
    for k, x in enumerate(states):
        slot = 0
        if x[0] == 7:
            rows[k, slot], weights[k, slot] = x, 5
            slot += 1
        for i, j in _EDGES:
            if x[i] == 7 and x[j] == 2:
                target = x.copy()
                target[i], target[j] = x[j], x[i]
                rows[k, slot], weights[k, slot] = target, -5 + 5j
                slot += 1
    return rows, weights


def _observe_selection(monkeypatch):
    # Observe Python tracing only. No instrumentation runs inside XLA.
    seen = []
    original = lowering._selected_connections

    def record(mapping, flat, mels):
        seen.append((mapping.kind, flat.shape, mels.shape))
        return original(mapping, flat, mels)

    monkeypatch.setattr(lowering, "_selected_connections", record)
    return seen


@pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int32])
def test_select_after_reduction_and_resolved_emitted_reads(monkeypatch, dtype):
    seen = _observe_selection(monkeypatch)
    plan = _plan(_exchange())
    assert len(plan.actions) == 9
    public, estimator = lowering.make_kernel_pair(plan, 4, np.complex64, 5)
    states = np.array(list(product((2, 7), repeat=4)), dtype=dtype)
    x = jnp.asarray(states.reshape((2, 8, 4)))
    expected = _expected(states)
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        result = jax.block_until_ready(public(x))
    assert seen == [("xor", (16, 4), (16, 5))]
    for actual, ref in zip(result, expected, strict=True):
        assert actual.dtype == ref.dtype
        assert actual.shape == (2, 8, *ref.shape[1:])
        np.testing.assert_array_equal(actual.reshape(ref.shape), ref)
    # A previous public trace must not change the fixed-slot estimator.
    _, fixed = estimator(x)
    assert len(seen) == 1
    assert np.any(np.asarray(fixed).reshape(-1, 5) != expected[1])
    for actual, ref in zip(jax.jit(jax.vmap(public))(x), expected, strict=True):
        np.testing.assert_array_equal(actual.reshape(ref.shape), ref)


@pytest.mark.parametrize("shape", [(4,), (0, 4), (2, 0, 4), (3, 4)])
def test_scalar_and_empty_batches_preserve_padding(shape):
    _, kernel = planned_kernel(_exchange().build())
    states = np.full(shape, 2, np.int32)
    if states.size:
        states[..., 2] = 7
    expected = _expected(states.reshape(-1, 4))
    for actual, ref in zip(kernel(jnp.asarray(states)), expected, strict=True):
        assert actual.shape == (*shape[:-1], *ref.shape[1:])
        np.testing.assert_array_equal(actual.reshape(ref.shape), ref)


def _gather_shapes(graph):
    for eqn in graph.eqns:
        if eqn.primitive.name == "gather":
            yield eqn.invars[0].aval.shape
        for value in jax.tree.leaves(eqn.params):
            nested = getattr(value, "jaxpr", value)
            if hasattr(nested, "eqns"):
                yield from _gather_shapes(nested)


def test_lowering_does_not_index_a_batch_of_candidate_configurations():
    # Distinct extents identify the source batch, target classes and sites.
    # Inspect the operands, since both schedules return the same wide rows.
    _, kernel = planned_kernel(_exchange().build())
    ir = jax.make_jaxpr(kernel)(jax.ShapeDtypeStruct((7, 4), jnp.int32))
    operands = set(_gather_shapes(ir.jaxpr))
    assert (5, 4) in operands
    assert (7, 5, 4) not in operands


@pytest.mark.parametrize("kind", ["xor", "add", "replace", "unary"])
def test_selected_descriptors_preserve_padding_and_weight_derivatives(kind):
    table = np.array([[0, 1], [1, 0], [1, 1]], np.int32)
    mapping = {
        "xor": CoordinateMap("xor", table),
        "add": CoordinateMap("add", -table),
        "replace": CoordinateMap(
            "replace", np.array([[0, 2], [1, 0], [0, 0]], np.int32), table != 0
        ),
        "unary": CoordinateMap("unary", table != 0, changes=((0, 1), (1, 2), (2, 0))),
    }[kind]
    states = jnp.asarray(list(product(range(3), repeat=2))[:8], jnp.int32)
    live = jnp.asarray(list(product((False, True), repeat=3)))
    mels = live * jnp.array([1.5, -2.0, 4.0], jnp.float32)
    tangent = jnp.arange(mels.size, dtype=mels.dtype).reshape(mels.shape)
    full = mapping.apply(states)

    def eager(values):
        return jax.vmap(compact_connections)(full, values)

    def deferred(values):
        return lowering._selected_connections(mapping, states, values)

    for actual, expected in zip(jax.jit(deferred)(mels), eager(mels), strict=True):
        np.testing.assert_array_equal(actual, expected)

    def derivatives(fn):
        def weights(values):
            return fn(values)[1]

        _, jvp = jax.jvp(weights, (mels,), (tangent,))
        _, pullback = jax.vjp(weights, mels)
        return jvp, pullback(tangent)[0]

    for actual, expected in zip(derivatives(deferred), derivatives(eager), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "dtype, low, high, lookups",
    [
        (np.int8, 0, 7, 1),
        (np.uint8, 0, 7, 1),
        (np.int8, -128, 127, 2),
        (np.uint8, 0, 255, 2),
    ],
)
def test_replacement_markers_never_hide_real_writes(dtype, low, high, lookups):
    # Use both dtype limits as source labels. Only the set of written
    # literals determines whether one of them can mark an unchanged site.
    limits = np.iinfo(dtype)
    states = jnp.asarray([[limits.min, limits.max, 3], [4, 5, 6]], dtype)
    mapping = CoordinateMap(
        "replace",
        np.array([[0, low, 0], [high, 0, low]], dtype),
        np.array([[False, True, False], [True, False, True]]),
    )
    indices = jnp.asarray([[1, 0], [0, 2]], jnp.int32)

    def selected(x, ids):
        return mapping.apply(x, indices=ids)

    result = jax.jit(selected)(states, indices)
    expected = np.array(
        [
            [[high, limits.max, low], [limits.min, low, 3]],
            [[4, low, 6], [0, 0, 0]],
        ],
        dtype,
    )
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype
    ir = jax.make_jaxpr(selected)(states, indices)
    assert list(_gather_shapes(ir.jaxpr)).count((2, 3)) == lookups


@pytest.mark.parametrize("kind", ["zero", "cycle", "unit_wrap"])
def test_literal_zero_and_guarded_permutations_preserve_the_local_domain(
    kind, monkeypatch
):
    seen = _observe_selection(monkeypatch)
    hi = fock_space(2, N=3)
    i = s.site("i").value
    update = {
        "zero": s.write("i", 0),
        "cycle": s.Update.cond(
            i < 2, if_true=s.shift("i", 1), if_false=s.write("i", 0)
        ),
        "unit_wrap": s.shift_mod("i", 1),
    }[kind]
    op = (
        s.SymbolicOperatorBuilder(hi, "three labels", dtype="complex64")
        .for_each_site("i")
        .where(i > 0 if kind == "zero" else i != 1)
        .emit(update, matrix_element=1.0)
        .build()
    )
    x = jnp.asarray(list(product(range(3), repeat=3)), jnp.int32)
    compare_reference(op, x)
    if kind == "unit_wrap":
        # A single dense wrap already has a cheaper direct expression.
        assert not seen
    else:
        assert {k for k, _, _ in seen} == {"replace" if kind == "zero" else "unary"}


def test_hopping_selects_opposite_displacements_in_stable_order(monkeypatch):
    seen = _observe_selection(monkeypatch)
    hi = fock_space(3, N=3)
    i, j = s.site("i").value, s.site("j").value
    op = (
        s.SymbolicOperatorBuilder(hi, "directed hopping", dtype="complex64")
        .for_each(("i", "j"), over=((2, 0), (1, 2), (0, 1)))
        .where((i > 0) & (j < 3))
        .emit(s.hop("i", "j"), matrix_element=-(i * (j + 1.0)).sqrt())
        .build()
    )
    x = jnp.asarray(list(product(range(4), repeat=3)), jnp.int32)
    compare_reference(op, x)
    assert seen and all(kind == "add" for kind, _, _ in seen)


def test_unresolved_reads_in_nested_regions_require_materialised_targets(monkeypatch):
    seen = _observe_selection(monkeypatch)
    plan = _plan(_exchange())
    assert lowering._source_only(plan)
    first, *rest = plan.scalar_batches
    predicate, guard, _ = first.expressions
    amplitude = ("select", predicate, ("target_read", 0, 1), ("read", 0))
    batch = replace(first, expressions=(predicate, guard, amplitude))
    altered = replace(plan, scalar_batches=(batch, *rest))
    assert not lowering._source_only(altered)
    public, _ = lowering.make_kernel_pair(altered, 4, np.complex64, 5)
    x = jnp.asarray([2, 7, 2, 2], jnp.int32)
    rows, weights = public(x)
    assert not seen
    np.testing.assert_array_equal(rows[0], x)
    assert weights[0] == 7


def test_collision_cancellation_and_dynamic_target_reads_use_original_path(monkeypatch):
    seen = _observe_selection(monkeypatch)
    hi = fock_space(1, N=3)
    states = jnp.asarray(list(product((0, 1), repeat=3)), jnp.int32)
    colliding = (
        s.SymbolicOperatorBuilder(hi, "may coincide")
        .for_each_site("i")
        .emit(s.write("i", 0), matrix_element=1.0)
        .globally()
        .emit(matrix_element=-2.0)
    )
    assert _plan(colliding).connectivity.collision_components
    compare_reference(colliding.build(), states)
    dynamic = (
        s.SymbolicOperatorBuilder(hi, "computed destination")
        .globally()
        .emit(s.write(s.source_index(0), 1), matrix_element=s.target_index(0))
        .emit(s.shift_mod(2, 1), matrix_element=s.source_index(1))
    )
    assert not lowering._source_only(_plan(dynamic))
    compare_reference(dynamic.build(), states)
    assert not seen


def test_keep_raw_rows_one_optional_slot_and_unproved_schedules(monkeypatch):
    seen = _observe_selection(monkeypatch)
    x = jnp.asarray(list(product((2, 7), repeat=4)), jnp.int32)
    compare_reference(_exchange().build(), x, dedup=False)
    spins = jnp.where(x == 7, 1, -1).astype(jnp.int32)
    compare_reference(hamiltonian(spin_space(0.5, 4), "ising"), spins)
    plan = _plan(_exchange())
    expected = _expected(np.asarray(x))
    for fallback in (
        replace(plan, dense_table_limit=1),
        replace(plan, connectivity=replace(plan.connectivity, proof_max=2**32)),
        replace(plan, local_states=()),
    ):
        public, _ = lowering.make_kernel_pair(fallback, 4, np.complex64, 5)
        for actual, ref in zip(public(x), expected, strict=True):
            np.testing.assert_array_equal(actual, ref)
    public, _ = lowering.make_kernel_pair(plan, 4, np.complex64, 5)
    public(x.astype(jnp.float32))
    weak = jnp.broadcast_to(jnp.asarray(2), (4, 4))
    assert weak.weak_type
    public(weak)
    assert not seen
    public(x)
    assert len(seen) == 1
