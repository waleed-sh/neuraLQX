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
from neuralqx.operator import symbolic as s
from tests.operators.precision import assert_close

from .reference import spin_space
from .test_physics import hamiltonian
from .test_physics import independent_matrix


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
    assert op._estimator_kernel is None
    flips = (
        s.SymbolicOperatorBuilder(hi, "updates")
        .for_each_site("i")
        .emit(s.write("i", 1), matrix_element=1.0)
        .compile(deduplicate_connected_components=False)
    )
    # Some inputs happen to be fixed points. That is not a static identity.
    assert flips._estimator_kernel is None
