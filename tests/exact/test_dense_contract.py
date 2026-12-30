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


"""Allocation, operator and backend failure contracts for full diagonalisation."""

import jax.numpy as jnp
import pytest
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

import neuralqx as nqx


@pytest.mark.parametrize(
    "matrix",
    [
        [[1.0, 0.0], [1.0, 1.0]],
        [[0.0, 1e-20], [0.0, 0.0]],
        [[1.0, 2j], [2j, 1.0]],
        [[1j, 0.0], [0.0, 0.0]],
    ],
)
def test_invalid_hermiticity_claim_is_rejected_before_solving(matrix):
    operator = MatrixRows(levels(2), matrix=jnp.asarray(matrix), hermitian=True)
    with pytest.raises(ValueError, match="Hermitian"):
        nqx.exact.full_ed(operator)


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_invalid_initial_block_cannot_be_hidden_by_valid_final_block(value):
    operator = MatrixRows(levels(3), matrix=jnp.diag(jnp.array([value, 1.0, 2.0])))
    with pytest.raises(ValueError, match="finite"):
        nqx.exact.full_ed(operator, chunk_size=2)


def test_memory_budget_checked_before_connectivity(monkeypatch):
    operator = MatrixRows(levels(3), matrix=jnp.eye(3))

    def unexpected_call(*args, **kwargs):
        pytest.fail("The memory guard must run before materialising operator rows.")

    monkeypatch.setattr(MatrixRows, "get_conn_padded", unexpected_call)
    with pytest.raises(MemoryError, match="max_bytes"):
        nqx.exact.full_ed(operator, max_bytes=1)


@pytest.mark.parametrize("max_bytes", [0, -1, True, 2.5])
def test_byte_budget_is_a_positive_integer(max_bytes):
    operator = MatrixRows(levels(2), matrix=jnp.eye(2))
    with pytest.raises((ValueError, TypeError), match="max_bytes"):
        nqx.exact.full_ed(operator, max_bytes=max_bytes)


@pytest.mark.parametrize("vectors", [True, False])
def test_nonfinite_solver_results_fail_explicitly(monkeypatch, vectors):
    operator = MatrixRows(levels(2), matrix=jnp.eye(2))
    if vectors:
        monkeypatch.setattr(
            jnp.linalg,
            "eigh",
            lambda *args, **kwargs: (jnp.ones(2), jnp.full((2, 2), jnp.nan)),
        )
    else:
        monkeypatch.setattr(
            jnp.linalg, "eigvalsh", lambda *args, **kwargs: jnp.full(2, jnp.nan)
        )
    with pytest.raises(RuntimeError, match="non-finite"):
        nqx.exact.full_ed(operator, compute_eigenvectors=vectors)
