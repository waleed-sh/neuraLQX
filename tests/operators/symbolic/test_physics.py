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


"""Dense, estimator and optimization checks against independent matrices."""

from functools import reduce

import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax
from neuralqx.driver import VMC
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import symbolic as s
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from neuralqx.vqs import expect_and_grad
from neuralqx.vqs import local_estimators

from ..precision import assert_close
from .reference import spin_space


def hamiltonian(hi, model):
    edges = [(i, i + 1) for i in range(hi.size - 1)]
    a, b = s.site("i").value, s.site("j").value
    builder = (
        s.SymbolicDiscreteJaxOperator(hi, model, hermitian=True)
        .for_each(("i", "j"), over=edges)
        .emit(matrix_element=1.3 * a * b)
    )
    if model == "ising":
        builder.for_each_site("i").emit(s.write("i", -a), matrix_element=-0.7)
    else:
        builder.for_each(("i", "j"), over=edges).where(a * b < 0).emit(
            s.swap("i", "j"), matrix_element=2.6
        )
    return builder.build()


def independent_matrix(size, model):
    x = np.asarray([[0, 1], [1, 0]])
    y = np.asarray([[0, 1j], [-1j, 0]])
    z = np.diag([-1, 1])

    def embed(entries):
        return reduce(np.kron, [entries.get(i, np.eye(2)) for i in range(size)])

    matrix = sum(1.3 * embed({i: z, i + 1: z}) for i in range(size - 1))
    if model == "ising":
        return matrix - sum(0.7 * embed({i: x}) for i in range(size))
    return matrix + sum(
        1.3 * (embed({i: x, i + 1: x}) + embed({i: y, i + 1: y}))
        for i in range(size - 1)
    )


class MatrixReference(ComputationalOperator):
    matrix: jax.Array
    basis: jax.Array

    dtype = property(lambda self: self.matrix.dtype)
    max_conn_size = property(lambda self: len(self.basis))
    is_hermitian = property(lambda self: True)
    adjoint = property(lambda self: self)

    def _get_conn_padded_kernel(self, state):
        weights = self.matrix[self.hilbert.states_to_numbers(state)]
        return jnp.where((weights != 0)[:, None], self.basis, state), weights


def vstate(hi, *, uniform=False):
    def apply(parameters, states):
        return states @ parameters["weights"]

    def init(key, shape, dtype):
        del key, shape, dtype
        return {
            "weights": (
                jnp.zeros(hi.size) if uniform else jnp.linspace(-0.1, 0.15, hi.size)
            )
        }

    state = VariationalState(
        sampler=MetropolisLocal(hi, n_chains=2),
        apply_fn=apply,
        init_fn=init,
        n_samples=16,
        seed=81,
    )
    state.samples = hi.all_states().reshape(2, -1, hi.size)
    return state


@pytest.mark.parametrize("size", [2, 3, 4])
@pytest.mark.parametrize("model", ["ising", "heisenberg"])
@pytest.mark.parametrize("optimized", [False, True])
def test_dense_sparse_and_connections(size, model, optimized):
    hi = spin_space(0.5, size)
    op = hamiltonian(hi, model).compile(optimize_kernels=optimized)
    expected = independent_matrix(size, model)
    assert_close(op.to_dense(), expected, atol=1e-12)
    assert_close(op.to_sparse().todense(), expected, atol=1e-12)
    for i, state in enumerate(hi.all_states()):
        targets, weights = op.get_conn(state)
        row = np.zeros(len(expected), complex)
        np.add.at(row, np.asarray(hi.states_to_numbers(targets)), np.asarray(weights))
        assert_close(row, expected[i], atol=1e-12)


@pytest.mark.parametrize("model", ["ising", "heisenberg"])
def test_local_estimators_and_gradients(model):
    hi = spin_space(0.5, 4)
    op = hamiltonian(hi, model).compile()
    matrix = jnp.asarray(independent_matrix(hi.size, model))
    reference = MatrixReference(hi, matrix, hi.all_states())
    state = vstate(hi)
    assert_close(
        local_estimators(state, op).data,
        local_estimators(state, reference).data,
        atol=1e-12,
    )
    actual_stats, actual_grad = expect_and_grad(state, op)
    reference_stats, reference_grad = expect_and_grad(state, reference)
    assert_close(actual_stats.mean, reference_stats.mean, atol=1e-12)
    assert_close(actual_grad["weights"], reference_grad["weights"], atol=1e-12)

    # Uniform samples equal the exact distribution when all parameters are zero.
    state = vstate(hi, uniform=True)
    stats, grad = expect_and_grad(state, op)

    def exact_energy(weights):
        psi = jnp.exp(hi.all_states() @ weights)
        return jnp.real(jnp.vdot(psi, matrix @ psi) / jnp.vdot(psi, psi))

    value, derivative = jax.value_and_grad(exact_energy)(state.parameters["weights"])
    assert_close(stats.mean, value, atol=1e-12)
    assert_close(grad["weights"], derivative, atol=1e-12)


@pytest.mark.parametrize("model", ["ising", "heisenberg"])
def test_native_vmc_matches_independent_matrix(model):
    hi = spin_space(0.5, 4)
    compiled = hamiltonian(hi, model).compile()
    reference = MatrixReference(
        hi, jnp.asarray(independent_matrix(hi.size, model)), hi.all_states()
    )
    state_a, state_b = vstate(hi), vstate(hi)
    driver_a = VMC(
        compiled, optax.sgd(0.02), variational_state=state_a, loss_name="Energy"
    )
    driver_b = VMC(
        reference, optax.sgd(0.02), variational_state=state_b, loss_name="Energy"
    )
    history_a, history_b = driver_a.run(3), driver_b.run(3)
    assert_close(
        state_a.parameters["weights"], state_b.parameters["weights"], atol=1e-11
    )
    for a, b in zip(history_a, history_b, strict=False):
        assert_close(a["Energy"].mean, b["Energy"].mean, atol=1e-11)


def test_native_algebra_and_positive_estimator():
    hi = spin_space(0.5, 3)
    symbolic_a, symbolic_b = hamiltonian(hi, "ising"), hamiltonian(hi, "heisenberg")
    a, b = independent_matrix(3, "ising"), independent_matrix(3, "heisenberg")
    compiled = symbolic_a.compile()
    for op, matrix in [
        (symbolic_a + symbolic_b, a + b),
        (compiled - symbolic_b, a - b),
        (symbolic_a @ symbolic_b, a @ b),
        (compiled @ symbolic_b, a @ b),
        (2j * symbolic_a, 2j * a),
    ]:
        executable = op.compile() if isinstance(op, s.AbstractSymbolicOperator) else op
        assert_close(executable.to_dense(), matrix, atol=1e-12)
        assert_close(executable.adjoint.to_dense(), matrix.conj().T, atol=1e-12)
    state = vstate(hi)
    stats, grad = expect_and_grad(state, compiled.squared())
    reference = MatrixReference(hi, jnp.asarray(a), hi.all_states())
    expected_stats, expected_grad = expect_and_grad(state, reference.squared())
    assert_close(stats.mean, expected_stats.mean, atol=1e-11)
    assert_close(grad["weights"], expected_grad["weights"], atol=1e-11)
