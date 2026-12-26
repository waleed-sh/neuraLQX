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


"""Exact Born expectations, local estimators, and complex-coordinate derivatives."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import InverseExpectationCost
from neuralqx.operator import PenaltyCost
from neuralqx.operator import SumOfSquares
from neuralqx.operator import VertexSum
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState

from ..reference import A
from ..reference import B
from ..reference import C
from ..reference import matrices


def log_amplitude(params, x):
    return params["z"][x[..., 0].astype(jnp.int32)]


def problem(populations):
    a, b, c = matrices()
    # Enumerating configurations with these multiplicities gives the exact Born
    # law at z. The phases make transposition and complex conjugation observable.
    z = np.log(np.sqrt(populations)) + 1j * np.array([0.3, -0.5, 0.7])
    rows = np.repeat(np.arange(3, dtype=np.int32), populations)
    state = VariationalState(
        sampler=MetropolisLocal(a.hilbert, n_chains=1),
        apply_fn=log_amplitude,
        parameters={"z": jnp.asarray(z)},
        n_samples=len(rows),
        seed=12,
    )
    state.samples = jnp.asarray(rows[None, :, None])
    return state, (a, b, c), z, rows


def quotient(matrix, psi):
    return np.vdot(psi, matrix @ psi) / np.vdot(psi, psi)


def finite_gradient(fun, z):
    # The optimizer convention stores dE/dRe(z) + i dE/dIm(z).
    h = 2e-5
    basis = np.eye(len(z))
    return np.array(
        [
            (
                fun(z + h * e)
                - fun(z - h * e)
                + 1j * (fun(z + 1j * h * e) - fun(z - 1j * h * e))
            )
            / (2 * h)
            for e in basis
        ]
    )


def objective(kind, ops):
    a, b, c = ops
    gram_a, gram_b = A.conj().T @ A, B.conj().T @ B
    if kind == "hermitian":
        return c, C
    if kind == "linear-penalty":
        return PenaltyCost(c, -1.5), -1.5 * C
    if kind == "explicit-product":
        return a.adjoint @ a, gram_a
    if kind == "adjoint-then-square":
        return a.adjoint.squared(), A @ A.conj().T
    if kind == "square":
        return a.squared(), gram_a
    if kind == "separate-squares":
        return SumOfSquares((a, b)), gram_a + gram_b
    if kind == "python-sum":
        return sum(x.squared() for x in (a, b)), gram_a + gram_b
    if kind == "coherent-square":
        mixed = A + 0.75j * B
        return (a + 0.75j * b).squared(), mixed.conj().T @ mixed
    if kind == "vertex-square":
        mixed = -0.5 * A + B
        return (
            VertexSum(
                (a, b), coefficients=(-0.5, 1), vertices=("left", "right")
            ).squared(),
            mixed.conj().T @ mixed,
        )
    if kind == "destructive-interference":
        return (a - a).squared(), np.zeros_like(A)
    raise ValueError(kind)


@pytest.mark.parametrize(
    "populations", [(1, 1, 1), (1, 2, 4)], ids=["uniform", "unequal-Born-weights"]
)
@pytest.mark.parametrize(
    "kind",
    [
        "hermitian",
        "linear-penalty",
        "explicit-product",
        "square",
        "adjoint-then-square",
        "separate-squares",
        "python-sum",
        "coherent-square",
        "vertex-square",
        "destructive-interference",
    ],
)
def test_expectation_and_complex_gradient_against_normalized_wavefunction(
    kind, populations
):
    state, ops, z, _ = problem(populations)
    op, matrix = objective(kind, ops)

    def energy(values):
        return quotient(matrix, np.exp(values)).real

    expected = energy(z)
    stats, gradient = state.expect_and_grad(op)
    np.testing.assert_allclose(state.expect(op).mean, expected, atol=8e-6, rtol=3e-6)
    np.testing.assert_allclose(stats.mean, expected, atol=8e-6, rtol=3e-6)
    np.testing.assert_allclose(
        gradient["z"], finite_gradient(energy, z), atol=1e-5, rtol=1e-5
    )
    # A uniform change of phase or log normalization leaves the quotient invariant.
    np.testing.assert_allclose(np.sum(gradient["z"]), 0, atol=1e-5)


@pytest.mark.parametrize(
    "kind",
    [
        "scaled",
        "sum",
        "product",
        "reversed-product",
        "vertex",
        "adjoint",
        "squared",
        "separate-squares",
        "coherent-square",
    ],
)
def test_each_local_estimator_and_its_born_mean(kind):
    state, (a, b, c), z, rows = problem((1, 2, 4))
    psi = np.exp(z)
    if kind in {"squared", "coherent-square", "separate-squares"}:
        parents = {
            "squared": [A],
            "coherent-square": [A + 1j * B],
            "separate-squares": [A, B],
        }[kind]
        op = {
            "squared": a.squared(),
            "coherent-square": (a + 1j * b).squared(),
            "separate-squares": SumOfSquares((a, b)),
        }[kind]
        expected = sum(abs(p @ psi / psi) ** 2 for p in parents)
    else:
        op, mat = {
            "scaled": (1.25j * a, 1.25j * A),
            "sum": (a - b, A - B),
            "product": (a @ b, A @ B),
            "reversed-product": (b @ a, B @ A),
            "adjoint": (a.adjoint, A.conj().T),
            "vertex": (
                VertexSum((a, c), coefficients=(1j, -2), vertices=("u", "v")),
                1j * A - 2 * C,
            ),
        }[kind]
        expected = mat @ psi / psi
    local = np.asarray(state.local_estimators(op).data).ravel()
    np.testing.assert_allclose(local, expected[rows], atol=4e-6, rtol=3e-6)
    np.testing.assert_allclose(
        state.expect(op).mean, expected[rows].mean(), atol=4e-6, rtol=3e-6
    )


@pytest.mark.parametrize(
    "factor,alpha,eps", [(1.0, 2.0, 0.125), (-0.5, 0.3, 0.25), (2.0, -5.0, 0.5)]
)
def test_inverse_penalty_applies_to_the_mean_and_differentiates_it(factor, alpha, eps):
    state, (_, _, c), z, rows = problem((1, 2, 4))
    op = InverseExpectationCost(c, factor=factor, alpha=alpha, eps=eps)

    def energy(values):
        return factor / (alpha + quotient(C, np.exp(values)).real + eps) ** 2

    mean = quotient(C, np.exp(z)).real
    slope = -2 * factor / (alpha + mean + eps) ** 3
    expected_local = energy(z) + slope * ((C @ np.exp(z)) / np.exp(z) - mean)
    measured, grad = state.expect_and_grad(op)
    np.testing.assert_allclose(
        state.local_estimators(op).data.ravel(), expected_local[rows], atol=5e-6
    )
    np.testing.assert_allclose(measured.mean, energy(z), atol=3e-6)
    np.testing.assert_allclose(
        grad["z"], finite_gradient(energy, z), atol=7e-6, rtol=4e-6
    )
