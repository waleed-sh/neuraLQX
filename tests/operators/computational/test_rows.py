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


"""A user row kernel can emit interfering paths to the same physical ket."""

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.config import config
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import coalesce_connections

from ..reference import assemble
from ..reference import levels


class InterferingPaths(ComputationalOperator):
    strength: object

    dtype = property(lambda self: self.strength.dtype)
    max_conn_size = property(lambda self: 5)
    is_hermitian = property(lambda self: False)
    adjoint = property(lambda self: NotImplemented)

    def _get_conn_padded_kernel(self, row):
        q = row[0]
        labels = jnp.stack(
            [row, (row + 1) % 3, (row + 1) % 3, (row + 2) % 3, (row + 2) % 3]
        )
        weights = jnp.stack(
            [q + 0j, self.strength, 1j * q, -self.strength, self.strength]
        )
        return labels, weights


def physical_rows(labels, strength):
    matrix = np.diag(np.arange(3)).astype(complex)
    for i in range(3):
        matrix[i, (i + 1) % 3] += strength + 1j * i
    return matrix[labels]


@pytest.mark.jaxjit
@pytest.mark.parametrize("leading", [(), (1,), (5,), (2, 3), (2, 1, 3), (0,), (2, 0)])
@pytest.mark.parametrize("mode", ["direct", "chunked", "configured"])
def test_user_kernel_preserves_physical_rows_and_batch_axes(leading, mode):
    op = InterferingPaths(levels(), jnp.asarray(-1j))
    labels = (np.arange(int(np.prod(leading))) % 3).reshape(leading)
    states = jnp.asarray(labels[..., None], jnp.int32)
    kwargs = {
        "direct": {"use_streaming": False},
        "chunked": {"use_streaming": True, "chunk_size": 2},
        "configured": {},
    }[mode]
    with config.patch(
        {
            "operator_streaming_enabled": mode == "configured",
            "operator_streaming_chunk_size": 2,
        }
    ):
        rows, amps = jax.jit(lambda h, x: h.get_conn_padded(x, **kwargs))(op, states)
    assert rows.shape == (*leading, 5, 1) and amps.shape == (*leading, 5)
    expected = physical_rows(labels, -1j)
    np.testing.assert_array_equal(assemble(rows, amps, 3), expected)
    unique, weights = jax.jit(lambda h, x: h.get_conn_coalesced(x))(op, states)
    np.testing.assert_array_equal(assemble(unique, weights, 3), expected)
    np.testing.assert_array_equal(
        op.n_conn(states), np.count_nonzero(expected, axis=-1)
    )
    np.testing.assert_array_equal(
        np.asarray(unique)[np.asarray(weights) == 0],
        np.broadcast_to(states[..., None, :], unique.shape)[np.asarray(weights) == 0],
    )


@pytest.mark.parametrize("pad", [False, True])
def test_flattened_sections_delimit_each_independent_row(pad):
    op = InterferingPaths(levels(), jnp.asarray(-1j))
    labels = np.array([2, 0, 1, 2])
    expected = physical_rows(labels, -1j)
    ends = np.full(len(labels), -1)
    targets, weights = op.get_conn_flattened(
        labels.reshape(2, 2, 1), sections=ends, pad=pad
    )
    counts = np.full(len(labels), 5) if pad else np.count_nonzero(expected, axis=1)
    np.testing.assert_array_equal(ends, np.cumsum(counts))
    for label, row, begin, end in zip(
        labels, expected, np.r_[0, ends[:-1]], ends, strict=True
    ):
        np.testing.assert_array_equal(
            assemble(targets[begin:end], weights[begin:end], 3), row
        )
        x, m = op.get_conn([label])
        np.testing.assert_array_equal(assemble(x, m, 3), row)
    np.testing.assert_array_equal(op.to_dense(), physical_rows(np.arange(3), -1j))
    np.testing.assert_array_equal(
        op.to_sparse().todense(), physical_rows(np.arange(3), -1j)
    )


@given(
    st.lists(
        st.tuples(st.integers(0, 3), st.integers(-3, 3), st.integers(-3, 3)),
        min_size=7,
        max_size=7,
    )
)
def test_coalescing_matches_complex_addition_by_ket(branches):
    labels = np.array([b[0] for b in branches], dtype=np.int32)[:, None]
    values = np.array([complex(a, b) for _, a, b in branches], dtype=np.complex64)
    targets, weights = coalesce_connections(labels, values)
    active = np.asarray(weights) != 0
    expected = np.zeros(4, complex)
    np.add.at(expected, labels[:, 0], values)
    np.testing.assert_array_equal(assemble(targets, weights, 4), expected)
    assert len(set(np.asarray(targets)[active, 0])) == np.count_nonzero(expected)


@pytest.mark.parametrize(
    "states,kwargs,match",
    [
        (1, {}, "trailing"),
        ([[1, 2]], {}, "dimension"),
        ([1], {"chunk_size": 0}, "positive"),
        ([1], {"use_sharding": False, "use_streaming": False}, "either"),
    ],
)
def test_invalid_state_shapes_and_execution_policy_are_diagnosed(states, kwargs, match):
    op = InterferingPaths(levels(), jnp.asarray(1j))
    with pytest.raises(ValueError, match=match):
        op.get_conn_padded(states, **kwargs)
    with pytest.raises(ValueError, match="one state"):
        op.get_conn([[1], [2]])
