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


"""Compare static self-connection groups with raw rows and independent matrices."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import QuantumFluctuation
from neuralqx.operator import SumOfSquares
from neuralqx.operator import symbolic as s
from neuralqx.operator.computational import estimator_operator
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from neuralqx.vqs.estimators.operators import linear_operator_terms
from neuralqx.vqs.estimators.operators import squared_operator_parents
from tests.operators.precision import assert_close

from .reference import spin_space
from .test_physics import hamiltonian
from .test_physics import independent_matrix
from .test_physics import vstate


@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("model", ["ising", "heisenberg"])
def test_estimator_rows_preserve_raw_connectivity_and_dense_action(model, optimized):
    hi = spin_space(0.5, 4)
    op = hamiltonian(hi, model).compile(
        optimize_kernels=optimized, deduplicate_connected_components=False
    )
    basis = hi.all_states()
    raw, mels = op.get_conn_padded(basis)
    view = op._estimator_view
    assert view is op._estimator_view
    assert view._estimator_kernel is None
    assert op.max_conn_size == mels.shape[-1] == (7 if model == "ising" else 6)
    assert view.max_conn_size == op.max_conn_size - 2
    np.testing.assert_array_equal(raw[:, :3], jnp.repeat(basis[:, None], 3, axis=1))
    expected = independent_matrix(hi.size, model)
    assert_close(view.to_dense(), expected, atol=1e-12)
    assert_close(op.to_dense(), expected, atol=1e-12)


@pytest.mark.parametrize("optimized", [False, True])
def test_interleaved_complex_guards_and_emitted_state_reads(optimized):
    hi = spin_space(0.5, 3)
    x = s.site("i").value
    y = s.emitted("i").value
    op = (
        s.SymbolicOperatorBuilder(hi, "interleaved", dtype="complex64")
        .for_each_site("i")
        .where(x > 0)
        .emit(matrix_element=2j * y)
        .emit(s.write("i", -x), matrix_element=3j * y)
        .emit(matrix_element=-1j * x)
        .compile(optimize_kernels=optimized, deduplicate_connected_components=False)
    )
    basis = hi.all_states().reshape(2, 4, 3)
    xp, mels = jax.jit(op._estimator_view.get_conn_padded)(basis)
    assert op.max_conn_size == 9
    assert mels.shape == (2, 4, 4)
    np.testing.assert_array_equal(xp[..., 0, :], basis)
    np.testing.assert_array_equal(mels[..., 0], 1j * (basis > 0).sum(axis=-1))
    np.testing.assert_array_equal(mels[..., 1:], -3j * (basis > 0))
    for site in range(hi.size):
        np.testing.assert_array_equal(xp[..., 1 + site, :], basis.at[..., site].set(-1))


@pytest.mark.parametrize("optimized", [False, True])
def test_diagonal_cancellation_and_precision_fallback(optimized):
    hi = spin_space(0.5, 3)
    x = s.site("i").value
    op = (
        s.SymbolicOperatorBuilder(hi, "cancellation", dtype="float32")
        .for_each_site("i")
        .emit(matrix_element=x + np.float32(1e-40))
        .emit(matrix_element=-x)
        .compile(optimize_kernels=optimized, deduplicate_connected_components=False)
    )
    basis = hi.all_states()
    xp, mels = op._estimator_view.get_conn_padded(basis)
    assert mels.shape == (len(basis), 1)
    np.testing.assert_array_equal(xp[:, 0], basis)
    np.testing.assert_array_equal(mels, jnp.zeros_like(mels))


def test_deduplicated_rows_and_nontrivial_updates_keep_their_own_schedule():
    hi = spin_space(0.5, 3)
    op = hamiltonian(hi, "ising").compile()
    # Fixed slots preserve the deduplicated width, unlike raw diagonal aggregation.
    assert op._estimator_view is not None
    assert op._estimator_view.max_conn_size == op.max_conn_size == 4
    flips = (
        s.SymbolicOperatorBuilder(hi, "updates")
        .for_each_site("i")
        .emit(s.write("i", 1), matrix_element=1.0)
        .compile(deduplicate_connected_components=False)
    )
    # Some inputs happen to be fixed points. That is not a static identity.
    assert flips._estimator_kernel is None


@pytest.mark.parametrize("stream", [False, True])
def test_simplify_before_products_and_keep_the_public_row_contract(stream):
    hi = spin_space(0.5, 4)
    h = hamiltonian(hi, "ising").compile(deduplicate_connected_components=False)
    h2 = h @ h
    states = hi.all_states()

    def prepare(x):
        return prepare_discrete_connections(
            h2,
            x,
            operator_streaming=stream,
            operator_streaming_chunk_size=3 if stream else None,
        )

    xp, mels, owners = jax.jit(prepare)(states)
    assert owners is None
    assert xp.shape == (16, 25, 4)
    assert mels.shape == (16, 25)
    assert h2.max_conn_size == 49
    assert h2.get_conn_padded(states)[1].shape == (16, 49)
    view = estimator_operator(h2)
    assert view is estimator_operator(h2)
    assert estimator_operator(view) is view
    assert_close(
        view.to_dense(), np.linalg.matrix_power(independent_matrix(4, "ising"), 2), atol=1e-12
    )
    combined = (0.25 * h + h) @ h
    assert estimator_operator(combined).max_conn_size == 50
    assert_close(estimator_operator(combined).to_dense(), combined.to_dense(), atol=1e-12)
    assert [t.operator.max_conn_size for t in linear_operator_terms(h + h2)] == [5, 25]
    assert [p.max_conn_size for p in squared_operator_parents(SumOfSquares((h, h2)))] == [5, 25]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_exact_energy_fluctuation_statistics_and_gradients(stream, deduplicate):
    hi = spin_space(0.5, 4)
    z = s.site("i").value
    h = (
        s.SymbolicOperatorBuilder(hi, "longitudinal field", hermitian=True)
        .for_each(("i", "j"), over=[(0, 1), (1, 2), (2, 3)])
        .emit(matrix_element=z * s.site("j").value + 0.5 * z)
        .for_each_site("i")
        .emit(s.write("i", -z), matrix_element=-0.75)
        .compile(deduplicate_connected_components=deduplicate)
    )
    assert h._estimator_view is not None
    state = vstate(hi, uniform=True)
    # Enumerating each basis vector once is exact at zero log weights.
    # The longitudinal field makes both derivatives nonzero there.
    x = np.asarray(hi.all_states(), dtype=float)
    matrix = np.diag((x[:, :-1] * (x[:, 1:] + 0.5)).sum(axis=1))
    matrix -= 0.75 * (np.sum(x[:, None] != x[None, :], axis=2) == 1)
    e = matrix.sum(axis=1)
    e2 = matrix @ e
    options = dict(operator_streaming=stream, operator_streaming_chunk_size=3 if stream else None)
    for action, expected, rows in (
        (h, e.mean(), e),
        (QuantumFluctuation(h), e2.mean() - e.mean() ** 2, e2 - 2 * e.mean() * e),
    ):
        stats, grad = state.expect_and_grad(action, **options)
        assert_close(stats.mean, expected, atol=1e-10)
        assert_close(stats.variance, np.var(rows), atol=1e-10)
        derivative = 2 * np.mean(x * rows[:, None], axis=0)
        assert np.any(derivative)
        assert_close(grad["weights"], derivative, atol=1e-10)
