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
from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.lowering.access import _MAX_CELLS
from neuralqx.operator.symbolic.compiler.lowering.access import access_pattern
from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import _map_inputs
from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import _static_take

from ..reference import spin_space
from .test_kernel_planning import compare_reference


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


@pytest.mark.parametrize(
    "ids",
    [
        ((0, 3, 1), (1, 3, 2), (2, 3, 0), (3, 3, 1)),
        ((2, 2, 2),) * 4,
        ((1, 1, 0),),
    ],
)
def test_mixed_static_regular_and_irregular_columns_preserve_lanes(ids):
    table = np.array(ids, np.int32)
    states = jnp.arange(12, dtype=jnp.int32).reshape(3, 4)

    def run(x):
        return _map_inputs(x, ids, jnp.asarray(table), lambda inputs: jnp.stack(inputs))

    np.testing.assert_array_equal(
        jax.jit(jax.vmap(run))(states), np.asarray(states)[:, table]
    )


def test_reordered_periodic_bindings_match_the_interpreter_with_emitted_values():
    hi = spin_space(0.5, 4)
    cycle = ((3, 0), (0, 1), (1, 2), (2, 3))
    x, y = s.site("i"), s.site("j")
    builder = s.SymbolicOperatorBuilder(hi, "repeated wraps", dtype="complex64")
    builder.for_each(("i", "j"), over=cycle * 2).emit(
        matrix_element=(x.value - 1j * y.value)
    ).emit_if(x != y, s.swap("i", "j"), matrix_element=s.emitted("j").value + 1j)
    builder.for_each(("i", "j"), over=((2, 0), (1, 0), (0, 0), (3, 0))).emit(
        s.affine("i", scale=-1), matrix_element=x.value * y.value
    )
    states = jnp.asarray(hi.all_states(), jnp.int32).reshape(2, 8, 4)
    for dedup in (False, True):
        compare_reference(builder.build(), states, dedup)


def test_periodic_scalar_kernel_uses_views_instead_of_gathers():
    hi = spin_space(0.5, 6)
    op = (
        s.SymbolicOperatorBuilder(hi, "ring diagonal")
        .for_each(("i", "j"), over=tuple((a, (a + 1) % 6) for a in range(6)))
        .emit(matrix_element=s.site("i").value * s.site("j").value)
        .compile(deduplicate_connected_components=False)
    )
    states = jnp.asarray(hi.all_states(), jnp.int32)
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        lowered = jax.jit(op.get_conn_padded).lower(states)
        _, weights = jax.block_until_ready(lowered.compile()(states))
    np.testing.assert_array_equal(weights, states * jnp.roll(states, -1, axis=-1))
    ir = lowered.as_text().lower()
    assert "stablehlo.gather" not in ir
    assert "callback" not in ir


@pytest.mark.multidevice
def test_site_partition_declines_structured_reordering_but_sharded_rows_stay_local():
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from neuralqx.operator.symbolic.compiler.lowering.access import local_axis
    from tests.sharding.layouts import check_slices
    from tests.sharding.layouts import place
    from tests.sharding.layouts import work_mesh
    from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE

    n = jax.device_count()
    if n < 2:
        pytest.skip("requires a partitioned vector")
    explicit = jax.make_mesh(
        (n,), ("sites",), axis_types=(jax.sharding.AxisType.Explicit,)
    )
    split = jax.device_put(
        np.arange(4 * n, dtype=np.int32), NamedSharding(explicit, P("sites"))
    )
    assert not local_axis(split)
    assert not bool(jax.jit(lambda v: jnp.asarray(local_axis(v)))(split))
    host = np.arange(n * 16, dtype=np.int32).reshape(n * 4, 4)
    mesh = work_mesh(reverse=True)
    rows = place(host, mesh, mesh.axis_names[0])
    ids = ((0, 1), (1, 2), (2, 3), (3, 0))

    def evaluate(x):
        return _map_inputs(x, ids, jnp.asarray(ids), lambda pair: pair[0] - pair[1])

    executable = jax.jit(jax.vmap(evaluate)).lower(rows).compile()
    assert not _COLLECTIVE.findall(executable.as_text())
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        actual = jax.block_until_ready(executable(rows))
    check_slices(actual, host - np.roll(host, -1, axis=-1), partitions=n)


def test_avoid_nonlocal_rotation_temporaries_without_disabling_slices():
    short = access_pattern(np.roll(np.arange(8), -1), 8)
    assert short.use_view()
    assert not short.use_view(guarded=True)
    assert not access_pattern(np.roll(np.arange(256), 1), 256).use_view()
    assert not access_pattern(np.tile(np.roll(np.arange(8), 1), 32), 8).use_view()
    assert access_pattern(np.arange(0, 512, 2), 512).use_view(guarded=True)


def test_over_budget_columns_preserve_contiguous_slices_and_general_indexing(
    monkeypatch,
):
    from neuralqx.operator.symbolic.compiler.lowering import kernel_lowerer

    monkeypatch.setattr(kernel_lowerer, "_MAX_CELLS", 3)
    x = jnp.arange(6, dtype=jnp.int32)
    contiguous = np.arange(1, 5, dtype=np.int32).reshape(2, 2)
    irregular = np.asarray([[0, 2], [5, 1]], np.int32)
    for indices in (contiguous, irregular):

        def read(values, ids=indices):
            return _static_take(values, ids)

        lowered = jax.jit(read).lower(x)
        actual = lowered.compile()(x)
        np.testing.assert_array_equal(actual, np.arange(6)[indices])
        if indices is contiguous:
            assert "stablehlo.gather" not in lowered.as_text()
    ids = ((0, 1), (1, 3), (4, 5))
    result = _map_inputs(x, ids, jnp.asarray(ids), lambda pair: pair[0] - pair[1])
    np.testing.assert_array_equal(result, [-1, -2, -1])
