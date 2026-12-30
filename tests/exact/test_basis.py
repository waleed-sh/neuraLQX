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


"""Matrix rows preserve the physical basis and distinguish padding from leakage."""

import jax.numpy as jnp
import numpy as np
import pytest
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

import jax
import neuralqx as nqx
from neuralqx.exact._common import _lookup
from neuralqx.exact._common import _ordered_basis
from neuralqx.exact._common import prepare


def _plan(op, **kwargs):
    options = dict(chunk_size=2, max_states=5, compute_eigenvectors=False)
    return prepare(op, **{**options, **kwargs})


@pytest.mark.parametrize(
    "kwargs, error, message",
    [
        ({"compute_eigenvectors": 1}, TypeError, "compute_eigenvectors"),
        ({"chunk_size": False}, TypeError, "chunk_size"),
        ({"chunk_size": np.bool_(True)}, TypeError, "chunk_size"),
        ({"max_states": 3.9}, TypeError, "max_states"),
        ({"max_states": 2}, ValueError, "max_states"),
        ({"chunk_size": 0}, ValueError, "chunk_size"),
    ],
)
def test_static_options(kwargs, error, message):
    with pytest.raises(error, match=message):
        _plan(MatrixRows(levels(), matrix=jnp.eye(3)), **kwargs)


def test_require_matrix_rows_and_indexable_basis():
    with pytest.raises(TypeError, match="discrete operator"):
        _plan(jnp.eye(2))
    constraint = nqx.hilbert.CallableDiscreteConstraint(
        lambda x: jnp.sum(x, axis=-1) == 1
    )
    space = nqx.hilbert.HomogeneousDiscreteHilbert(
        levels().graph, nqx.hilbert.LocalRange(0, 1, 3), constraint=constraint
    )
    with pytest.raises(ValueError, match="indexable"):
        _plan(MatrixRows(space, matrix=jnp.eye(3)))


def test_integer_rows_use_floating_solver_and_cover_an_uneven_last_chunk():
    op = MatrixRows(levels(), matrix=jnp.eye(3, dtype=jnp.int32))
    plan = _plan(op)
    assert plan.dtype == np.dtype(np.float64 if jax.config.x64_enabled else np.float32)
    blocks = list(plan.blocks())
    assert [first for first, *_ in blocks] == [0, 2]
    for first, columns, values, valid in blocks:
        assert valid and values.dtype == plan.dtype
        np.testing.assert_array_equal(
            columns,
            np.broadcast_to(
                np.arange(first, first + len(values))[:, None], values.shape
            ),
        )


@pytest.mark.parametrize("active", [True, False])
def test_padding_does_not_hide_an_active_invalid_target(monkeypatch, active):
    def rows(self, states, **kwargs):
        values = jnp.zeros((len(states), 3)).at[0, 0].set(float(active))
        targets = jnp.full((len(states), 3, 1), -5, dtype=jnp.int32)
        return targets, values

    monkeypatch.setattr(MatrixRows, "get_conn_padded", rows)
    plan = _plan(MatrixRows(levels(), matrix=jnp.eye(3)))
    for _, _, _, valid in plan.blocks():
        assert bool(valid) == (not active)


@pytest.mark.parametrize("malformed", [True, False])
def test_reject_invalid_row_shapes_and_undeclared_phases(monkeypatch, malformed):
    def rows(self, states, **kwargs):
        n = len(states)
        return jnp.zeros((n, 2 if malformed else 3, 1)), 1j * jnp.ones((n, 3))

    monkeypatch.setattr(MatrixRows, "get_conn_padded", rows)
    plan = _plan(MatrixRows(levels(), matrix=jnp.eye(3)))
    with pytest.raises(ValueError, match="shapes" if malformed else "complex"):
        list(plan.blocks())


def test_table_lookup_keeps_enumerator_order_and_rejects_missing_rows():
    basis = jnp.asarray([[1, 1], [1, 0], [3, 3], [0, 1], [2, 1]], dtype=jnp.int32)
    table = _ordered_basis(basis)
    targets = jnp.array([[[0, 1], [1, 0], [3, 3]], [[-1, 0], [2, 2], [4, 0]]])
    cols, found = _lookup(table, targets)
    np.testing.assert_array_equal(cols[0], [3, 1, 2])
    np.testing.assert_array_equal(found, [[True] * 3, [False] * 3])
    cols, found = _lookup(_ordered_basis(basis[:1]), targets[:1])
    np.testing.assert_array_equal(cols, [[0, 0, 0]])
    assert not np.any(found)


@pytest.mark.parametrize("error", [None, "decoded", "label", "fractional"])
def test_custom_basis_methods_without_validation_keyword(error):
    class CustomSpace(nqx.hilbert.HomogeneousDiscreteHilbert):
        def numbers_to_states(self, labels):
            return labels if error == "decoded" else labels[..., None]

        def states_to_numbers(self, states):
            if error == "label":
                return states[..., 0, 0]
            labels = states[..., 0]
            return labels.astype(jnp.float32) if error == "fractional" else labels

    space = CustomSpace(levels().graph, nqx.hilbert.LocalRange(0, 1, 3))
    plan = _plan(MatrixRows(space, matrix=jnp.eye(3)))
    if error is None:
        assert all(bool(valid) for *_, valid in plan.blocks())
    else:
        with pytest.raises(ValueError, match=r"decoded|integer basis label"):
            list(plan.blocks())
