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


"""Execution contracts for zero-width, malformed and differentiable user kernels."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import coalesce_connections
from neuralqx.operator.connectivity import pack_local_indices

from ..reference import A
from ..reference import B
from ..reference import MatrixRows
from ..reference import levels
from ..reference import matrices


class IncorrectStates(MatrixRows):
    def _get_conn_padded_kernel(self, x):
        return x[None], jnp.ones(self.max_conn_size)


class IncorrectWeights(MatrixRows):
    def _get_conn_padded_kernel(self, x):
        return jnp.broadcast_to(x, (self.max_conn_size, len(x))), jnp.ones(1)


@pytest.mark.parametrize("cls", [IncorrectStates, IncorrectWeights])
def test_a_malformed_user_kernel_fails_at_its_public_boundary(cls):
    form = cls(levels(), jnp.asarray(A))
    with pytest.raises(ValueError, match=r"[Ss]hape"):
        form.get_conn_padded([[0], [1]])


@pytest.mark.parametrize("width", [0, 1, 7])
def test_zero_connections_and_cancellation_have_well_defined_derivatives(width):
    states = jnp.zeros((2, width, 3), jnp.int32)
    amplitude = jnp.arange(2 * width, dtype=jnp.float32).reshape(2, width)
    out, weights = coalesce_connections(states, amplitude)
    assert out.shape == states.shape and weights.shape == amplitude.shape
    np.testing.assert_array_equal(weights.sum(-1), amplitude.sum(-1))
    grad = jax.grad(lambda m: jnp.sum(coalesce_connections(states, m)[1]))(amplitude)
    if width:
        # Only rows with nonzero physical totals are differentiable through the
        # active-slot mask. Avoid taking a derivative on the support boundary.
        active = np.asarray(amplitude.sum(-1)) > 0
        np.testing.assert_array_equal(grad[active], 1)


@pytest.mark.parametrize("sizes", [(1,), (4, 7, 1), (2**18, 2**13, 16, 1), (2**40, 2)])
def test_packed_local_keys_are_lossless_for_distinct_neighbor_states(sizes):
    rng = np.random.default_rng(814)
    digits = np.stack(
        [rng.integers(0, min(s, 2**30), 32, dtype=np.int32) for s in sizes], axis=1
    )
    digits[-1] = digits[0]
    keys = np.asarray(
        jax.jit(lambda x: pack_local_indices(x, local_sizes=sizes))(jnp.asarray(digits))
    )
    np.testing.assert_array_equal(
        np.all(keys[:, None] == keys[None, :], axis=-1),
        np.all(digits[:, None] == digits[None, :], axis=-1),
    )


def test_coalescing_exposes_nonfinite_rows_and_preserves_small_transitions():
    tiny = np.finfo(np.float32).tiny
    labels = jnp.array([[2], [2], [0], [1], [1]], jnp.int32)
    x, w = coalesce_connections(
        labels, jnp.array([2.0, -2.0, tiny, np.nan, 1.0], jnp.float32)
    )
    active = np.asarray(w) != 0
    values = dict(zip(np.asarray(x)[active, 0], np.asarray(w)[active], strict=True))
    assert set(values) == {0, 1} and values[0] == tiny and np.isnan(values[1])
    with pytest.raises(ValueError):
        coalesce_connections(labels, jnp.ones((2, 2)))


def test_reflected_operators_preserve_operand_order_and_unsupported_types_can_defer():
    a, b, _ = matrices()
    for op, expected in [
        (a.__radd__(b), B + A),
        (a.__rsub__(b), B - A),
        (a.__rmatmul__(b), B @ A),
    ]:
        np.testing.assert_array_equal(op.to_dense(), expected)
    for operation in (a.__radd__, a.__rsub__, a.__rmatmul__, a.__rmul__, a.__mul__):
        assert operation(object()) is NotImplemented
    assert a.__pow__(0) is NotImplemented


@pytest.mark.parametrize(
    "shape,weights,match",
    [
        ((2, 2), (2, 2), "Connected states"),
        ((2, 2, 1), (4,), "Matrix elements"),
        ((2, 2, 1), (1, 4), "shapes disagree"),
    ],
)
def test_restoring_rows_rejects_misaligned_states_and_coefficients(
    shape, weights, match
):
    from neuralqx.operator._batching import restore_connected

    with pytest.raises(ValueError, match=match):
        restore_connected(
            jnp.zeros(shape), jnp.ones(weights), single=False, batch_shape=(2,)
        )


@pytest.mark.parametrize("pad", [False, True])
def test_unsplit_flattened_connections_preserve_each_row_in_input_order(pad):
    a, _, _ = matrices()
    rows = jnp.asarray([[2], [0], [1]])
    x, w = a.get_conn_flattened(rows, pad=pad)
    offsets = np.empty(3, dtype=np.int32)
    expected, weights = a.get_conn_flattened(rows, offsets, pad=pad)
    np.testing.assert_array_equal(x, expected)
    np.testing.assert_array_equal(w, weights)
    for row, i in zip(np.split(np.asarray(w), offsets[:-1]), [2, 0, 1], strict=True):
        np.testing.assert_array_equal(row[row != 0], A[i, A[i] != 0])


def test_hilbert_contract_is_checked_before_dense_basis_allocation():
    from neuralqx.hilbert import HomogeneousDiscreteHilbert

    with pytest.raises(TypeError):
        MatrixRows(object(), jnp.asarray(A))

    class Unranked(HomogeneousDiscreteHilbert):
        is_indexable = property(lambda self: False)

        def all_states(self, **kwargs):
            raise AssertionError("an unranked basis was enumerated")

    original = levels()
    form = MatrixRows(Unranked(original.graph, original.local_space), jnp.asarray(A))
    with pytest.raises((ValueError, TypeError, RuntimeError), match="indexable"):
        form.to_sparse()
