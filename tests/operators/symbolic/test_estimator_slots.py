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

"""Public packing and private fixed slots must represent the same matrix."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import symbolic as s
from neuralqx.operator.computational import estimator_operator
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from .reference import spin_space


def _guarded(**kwargs):
    hi = spin_space(0.5, 3)
    x, y = s.site("i").value, s.emitted("i").value
    flip = s.write("i", -x)
    return (
        s.SymbolicOperatorBuilder(hi, "overlapping guards", dtype="complex64")
        .for_each_site("i")
        .emit_if(x > 0, flip, matrix_element=2j * y)
        .emit_if(x > 0, flip, matrix_element=1j)
        .emit_if(x < 0, flip, matrix_element=1.0)
        .emit_if(x < 0, flip, matrix_element=-1.0)
        .compile(**kwargs)
    )


def _expected(source, *, packed):
    targets = np.tile(source, (len(source), 1))
    weights = np.zeros(len(source), dtype=np.complex64)
    for position, site in enumerate(np.flatnonzero(source > 0)):
        slot = position if packed else site
        targets[slot, site] *= -1
        weights[slot] = -1j
    return targets, weights


def _check_rows(result, states, *, packed):
    xp, mels = map(np.asarray, result)
    assert xp.shape == (*states.shape, 3)
    assert mels.shape == states.shape
    for idx in np.ndindex(states.shape[:-1]):
        expected = _expected(np.asarray(states[idx]), packed=packed)
        np.testing.assert_array_equal(xp[idx], expected[0])
        np.testing.assert_array_equal(mels[idx], expected[1])


@pytest.mark.parametrize("optimized", [False, True])
def test_public_rows_are_stable_after_aggregating_complex_cancellations(optimized):
    op = _guarded(optimize_kernels=optimized)
    states = op.hilbert.all_states().reshape(2, 4, 3)
    _check_rows(jax.jit(op.get_conn_padded)(states), states, packed=True)
    assert op.max_conn_size == 3
    assert np.count_nonzero(np.asarray(op.to_dense())) == 12


def test_unresolved_collisions_and_generic_lowering_use_public_rows():
    hi = spin_space(0.5, 3)
    op = (
        s.SymbolicOperatorBuilder(hi, "overlap")
        .for_each_site("i")
        .emit(s.write("i", 1), matrix_element=1.0)
        .compile()
    )
    assert estimator_operator(op) is op
    full = jnp.ones(3, jnp.int32)
    xp, mels = op.get_conn_padded(full)
    np.testing.assert_array_equal(mels, [3, 0, 0])
    np.testing.assert_array_equal(xp, np.ones((3, 3)))
    generic = _guarded(optimize_kernels=False)
    assert estimator_operator(generic) is generic


@pytest.mark.parametrize("stream", [False, True])
def test_private_slots_keep_holes_safe_through_streaming_and_jit(stream):
    op = _guarded()
    view = estimator_operator(op)
    assert view is not op
    assert estimator_operator(view) is view
    assert estimator_operator(op) is view
    assert view.max_conn_size == op.max_conn_size
    states = op.hilbert.all_states()

    def prepare(x):
        xp, mels, owners = prepare_discrete_connections(
            op,
            x,
            operator_streaming=stream,
            operator_streaming_chunk_size=2 if stream else None,
        )
        assert owners is None
        return xp, mels

    prepared = jax.jit(prepare)
    for data in (states, states[::-1]):
        _check_rows(prepared(data), data, packed=False)
        _check_rows(op.get_conn_padded(data), data, packed=True)
    np.testing.assert_array_equal(view.to_dense(), op.to_dense())


def test_trace_time_proof_gate_preserves_narrow_and_weak_input_assembly():
    from dataclasses import replace
    from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import (
        make_kernel_pair,
    )
    from .compiler.test_kernel_planning import planned_kernel
    from .test_physics import hamiltonian

    hi = spin_space(0.5, 3)
    plan, _ = planned_kernel(hamiltonian(hi, "heisenberg"))
    # A wider proof than int8 can represent must trigger exact assembly.
    plan = replace(plan, connectivity=replace(plan.connectivity, proof_max=256))
    width = len(plan.connectivity.groups)
    public, private = make_kernel_pair(plan, hi.size, np.float32, width)
    assert private is not None
    samples = jnp.array([[-1, -1, 1], [1, 1, -1]])
    for data in (samples.astype(jnp.int8), jnp.broadcast_to(jnp.asarray(1), (2, 3))):
        assert data.dtype == jnp.int8 or data.weak_type
        for a, b in zip(private(data), public(data), strict=True):
            np.testing.assert_array_equal(a, b)
    # The first exchange is inactive and the second is live. A compatible
    # input retains that gap, even if the public row was traced first.
    packed = public(samples)[1]
    fixed = private(samples)[1]
    assert np.all(np.asarray(packed[:, -1]) == 0)
    assert np.all(np.asarray(fixed[:, -1]) != 0)
    np.testing.assert_array_equal(public(samples)[1], packed)
    assert make_kernel_pair(plan, hi.size, np.int32, width)[1] is None
    assert make_kernel_pair(plan, hi.size, np.float32, width - 1)[1] is None
    assert make_kernel_pair(plan, hi.size, np.float32, width + 1)[1] is None


def test_tiny_constants_take_the_same_reference_path_in_both_views():
    hi = spin_space(0.5, 3)
    x = s.site("i").value
    op = (
        s.SymbolicOperatorBuilder(hi, "tiny", dtype="float32")
        .for_each_site("i")
        .emit_if(x > 0, s.write("i", -x), matrix_element=x + np.float32(1e-40))
        .compile()
    )
    view = estimator_operator(op)
    assert view is not op
    samples = hi.all_states()
    for a, b in zip(
        view.get_conn_padded(samples), op.get_conn_padded(samples), strict=True
    ):
        np.testing.assert_array_equal(a, b)
