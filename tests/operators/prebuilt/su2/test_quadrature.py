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


"""Independent numerical checks of the shared-Krylov SRQ solver."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator.prebuilt.su2.volume import srq_action

from ...precision import assert_close
from ...precision import tolerance


@pytest.mark.jaxjit
def test_order_128_keeps_the_zero_mode_of_a_projector():
    density = jnp.diag(jnp.array([1.0, 0.0]))
    action, residuals = jax.jit(
        lambda b: srq_action(lambda x: density @ x, b, 1.0, order=128, maxiter=4)
    )(jnp.ones(2))
    np.testing.assert_allclose(action, [1, 0], rtol=2e-6, atol=0)
    assert residuals.shape == (257,) and np.all(np.isfinite(residuals))
    assert np.max(residuals) < tolerance(single=2e-6, double=3e-12)


@pytest.mark.parametrize("adaptive", [False, True])
def test_multishift_srq_on_complex_hermitian_operator(adaptive):
    rng = np.random.default_rng(78)
    unitary, _ = np.linalg.qr(rng.normal(size=(7, 7)) + 1j * rng.normal(size=(7, 7)))
    eigenvalues = np.asarray([-3.0, -1.2, -0.2, 0.1, 0.4, 1.8, 2.3])
    q = jnp.asarray((unitary * eigenvalues) @ unitary.conj().T)
    root = jnp.asarray((unitary * np.sqrt(abs(eigenvalues))) @ unitary.conj().T)
    vector = jnp.asarray(rng.normal(size=7) + 1j * rng.normal(size=7))
    bound = jnp.max(jnp.sum(abs(q), axis=1))

    def evaluate(b):
        return srq_action(
            lambda x: q @ x, b, bound, order=128, maxiter=96, adaptive=adaptive
        )

    action, residuals = jax.jit(evaluate)(vector)
    assert float(jnp.max(residuals)) < tolerance(single=3e-6, double=1e-10)
    assert_close(action, root @ vector, atol=2e-10, rtol=1e-10)
    if not adaptive:
        # The fixed-iteration public path retains reverse-mode differentiation.
        actual = jax.grad(lambda b: jnp.sum(abs(evaluate(b)[0]) ** 2))(vector)
        expected = jax.grad(lambda b: jnp.sum(abs(root @ b) ** 2))(vector)
        assert_close(actual, expected, atol=2e-8, rtol=2e-9)


def test_multishift_srq_preserves_exact_kernel_and_reports_short_solve_failure():
    q = jnp.zeros((6, 6), dtype=jnp.complex128)
    q = q.at[0, 1].set(1j).at[1, 0].set(-1j)
    q = q.at[2, 3].set(3j).at[3, 2].set(-3j)
    vector = jnp.asarray([1, 2j, 3, 4j, 5, 6j])
    action, residuals = srq_action(
        lambda x: q @ x, vector, 3.0, order=128, maxiter=16, adaptive=True
    )
    assert_close(action, jnp.sqrt(jnp.asarray([1, 1, 3, 3, 0, 0])) * vector, atol=1e-10)
    np.testing.assert_array_equal(action[-2:], 0)
    assert jnp.max(residuals) < tolerance(single=3e-6, double=1e-12)
    _, residuals = srq_action(lambda x: q @ x, vector, 3.0, maxiter=1, adaptive=True)
    assert jnp.max(residuals) > 1e-4


@pytest.mark.jaxjit
@pytest.mark.parametrize("order,step", [(96, 0.75), (128, 0.75), (256, 1.0)])
@pytest.mark.parametrize("bound", [0.0, 1.0, 4.0])
def test_extreme_shifts_and_null_space_have_finite_actions_and_residuals(
    order, step, bound
):
    diagonal = jnp.array([bound, -bound / 4, 0])
    v = jnp.array([1.0, -0.5, 2.0])

    def apply(x):
        return srq_action(
            lambda b: diagonal * b, x, bound, order=order, step=step, maxiter=12
        )

    action, residual = jax.jit(apply)(v)
    expected = np.sqrt(np.abs(diagonal)) * np.asarray(v)
    # The coarsest node spacing introduces a small quadrature error independently of CG.
    np.testing.assert_allclose(action, expected, rtol=2e-6, atol=3e-7)
    np.testing.assert_array_equal(action[-1], 0)
    assert residual.shape == (2 * order + 1,)
    assert np.isfinite(residual).all()
    assert np.max(residual) < tolerance(single=3e-6, double=3e-11)


@pytest.mark.parametrize("scale", [0.01, 1.0, 12.0])
@pytest.mark.parametrize("adaptive", [True, False])
def test_resolvable_small_volume_eigenvalue_is_retained_and_scales_as_square_root(
    scale, adaptive
):
    # A small physical eigenvalue and an exact null space can coexist in one
    # sector. A cutoff on the magnitude of Q²b alone would erase this state.
    diagonal = jnp.asarray([scale, scale * 1e-4, 0.0])
    vector = jnp.asarray([0.0, 1.0, 0.0])
    result, residual = srq_action(
        lambda x: diagonal * x, vector, scale, order=128, maxiter=12, adaptive=adaptive
    )
    np.testing.assert_allclose(
        result, [0, np.sqrt(scale) * 0.01, 0], rtol=3e-6, atol=2e-8
    )
    assert np.max(residual) < tolerance(single=2e-6, double=1e-10)
