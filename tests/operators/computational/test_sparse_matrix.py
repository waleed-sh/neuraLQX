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


"""Sparse row and column views retain the matrix supplied by a user."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy import sparse

import jax
from neuralqx.operator import SparseMatrixOperator

from ..reference import assemble
from ..reference import levels


@pytest.mark.installed_wheel
@pytest.mark.jaxjit
@pytest.mark.parametrize("form", ["coo", "csr", "csc"])
@pytest.mark.parametrize("kind", ["empty", "integer", "complex", "duplicates"])
def test_scipy_input_and_both_lookup_orientations(form, kind):
    rows = np.array([0, 2, 2, 2, 1, 1])
    cols = np.array([2, 0, 1, 1, 2, 2])
    data = np.array([1j, 2 - 3j, 0.5j, -1j, 1.25, -1.25])
    if kind == "empty":
        rows, cols, data = rows[:0], cols[:0], data[:0]
    elif kind == "integer":
        data = np.array([2, -3, 1, 2, 1, -1])
    elif kind == "complex":
        rows, cols, data = rows[:3], cols[:3], data[:3]
    inputs = sparse.coo_array((data, (rows, cols)), shape=(4, 4)).asformat(form)
    original_data = inputs.data.copy()
    expected = np.zeros((4, 4), dtype=data.dtype)
    np.add.at(expected, (rows, cols), data)
    op = SparseMatrixOperator.from_scipy(levels(4), inputs)
    np.testing.assert_array_equal(inputs.data, original_data)
    for action, matrix in [
        (op, expected),
        (op.adjoint, expected.conj().T),
        (op.adjoint.adjoint, expected),
    ]:
        assert action.max_conn_size == max(1, np.count_nonzero(matrix, axis=1).max())
        np.testing.assert_array_equal(action.to_dense(), matrix)
        states = jnp.arange(4, dtype=jnp.int32).reshape(2, 2, 1)
        targets, weights = jax.jit(lambda h, x: h.get_conn_padded(x))(action, states)
        np.testing.assert_array_equal(
            assemble(targets, weights, 4), matrix.reshape(2, 2, 4)
        )
    if kind == "integer":
        assert op.dtype.kind == "f"


def test_replacing_shared_weights_updates_forward_and_adjoint_consistently():
    mat = sparse.coo_matrix(([1 + 2j, 3j], ([0, 1], [1, 2])), shape=(3, 3))
    op = SparseMatrixOperator.from_scipy(levels(), mat)
    for multiplier in [0, -1j]:
        replaced = op.replace(data=op.data * multiplier)
        expected = multiplier * mat.toarray()
        np.testing.assert_array_equal(replaced.to_dense(), expected)
        np.testing.assert_array_equal(replaced.adjoint.to_dense(), expected.conj().T)


@pytest.mark.parametrize("matrix", [np.eye(3), sparse.eye(2), sparse.csr_array((3, 4))])
def test_shape_and_sparse_format_validation(matrix):
    with pytest.raises(ValueError):
        SparseMatrixOperator.from_scipy(levels(), matrix)
