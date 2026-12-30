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


"""Check argument errors, resource limits and sparse convergence failures."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import linalg
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

import neuralqx as nqx
from neuralqx.exact._common import prepare


def _action():
    return MatrixRows(
        levels(3),
        matrix=jnp.asarray([[0.0, -1.0, 0.0], [-1.0, 0.0, -1.0], [0.0, -1.0, 0.0]]),
    )


@pytest.mark.parametrize(
    "name,value,error",
    [
        ("k", 0, ValueError),
        ("k", 4, ValueError),
        ("k", 1.3, TypeError),
        ("maxiter", -1, ValueError),
        ("maxiter", False, TypeError),
        ("tol", True, TypeError),
        ("tol", "0", TypeError),
        ("tol", float("nan"), ValueError),
        ("tol", -0.1, ValueError),
        ("tol", 1.0, ValueError),
        ("seed", True, TypeError),
        ("seed", -1, ValueError),
        ("seed", 1.5, TypeError),
        ("max_bytes", 0, ValueError),
    ],
)
def test_invalid_arguments(name, value, error):
    with pytest.raises(error, match=name):
        nqx.exact.lanczos_ed(_action(), **{name: value})


def test_memory_bound_includes_entries():
    op = _action()
    plan = prepare(op, max_states=3, chunk_size=1, compute_eigenvectors=False)
    for budget in (1, plan.row_bytes + 3 * (6 + 3 + 8) * 8):
        with pytest.raises(MemoryError, match="max_bytes"):
            nqx.exact.lanczos_ed(op, chunk_size=1, max_bytes=budget)


@pytest.mark.parametrize(
    "matrix,reason",
    [
        ([[0.0, 1.0], [2.0, 0.0]], "Hermitian"),
        ([[1j, 0.0], [0.0, 0.0]], "Hermitian"),
        ([[1.0, np.inf], [np.inf, 0.0]], "finite"),
    ],
)
def test_bad_matrix_cannot_be_declared_hermitian(matrix, reason):
    op = MatrixRows(levels(2), matrix=jnp.asarray(matrix), hermitian=True)
    with pytest.raises(ValueError, match=reason):
        nqx.exact.lanczos_ed(op)


def test_accepted_roundoff_uses_the_lower_triangle():
    a = jnp.array([[2.0, 1.0], [1.0, 2.0]])
    op = MatrixRows(levels(2), matrix=a.at[0, 1].add(jnp.finfo(a.dtype).eps))
    np.testing.assert_allclose(nqx.exact.lanczos_ed(op), [1.0], rtol=1e-14)


def test_nonconvergence_does_not_return_partial_results(monkeypatch):
    def fail(op, **kwargs):
        assert kwargs["maxiter"] == 2 and kwargs["tol"] == 1e-8
        raise linalg.ArpackNoConvergence("incomplete", np.array([]), np.empty((3, 0)))

    monkeypatch.setattr(linalg, "eigsh", fail)
    with pytest.raises(RuntimeError, match="eigenpair 1"):
        nqx.exact.lanczos_ed(_action(), maxiter=2, tol=1e-8)


@pytest.mark.parametrize(
    "candidate,message",
    [
        ([0.0, 0.0, 0.0], "independent"),
        ([0.0, 1.0, 0.0], "residual"),
    ],
)
def test_unusable_sparse_vectors_are_rejected(monkeypatch, candidate, message):
    def invalid(*args, **kwargs):
        return np.ones(1), np.array(candidate)[:, None]

    monkeypatch.setattr(linalg, "eigsh", invalid)
    with pytest.raises(RuntimeError, match=message):
        nqx.exact.lanczos_ed(_action())


def test_nonfinite_dense_fallback_is_rejected(monkeypatch):
    monkeypatch.setattr(
        np.linalg, "eigh", lambda matrix: (np.full(3, np.nan), np.eye(3))
    )
    with pytest.raises(RuntimeError, match="finite"):
        nqx.exact.lanczos_ed(_action(), k=3)


def test_coalescing_finite_paths_can_overflow(monkeypatch):
    # Exercise the host accumulation guard independently of JAX's x64 mode.
    op = _action()
    plan = prepare(op, max_states=3, chunk_size=3, compute_eigenvectors=False)

    def overflowing_rows(self):
        target = np.zeros((3, 2), dtype=np.int32)
        values = np.full((3, 2), np.finfo(np.float64).max)
        yield 0, target, values, True

    monkeypatch.setattr(type(plan), "blocks", overflowing_rows)
    with pytest.raises(ValueError, match="Coalesced"):
        nqx.exact.lanczos_ed(op)
