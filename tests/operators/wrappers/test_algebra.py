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


"""Matrix algebra for arbitrary user operators, including noncommuting products."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import InverseExpectationCost
from neuralqx.operator import PenaltyCost
from neuralqx.operator import ProductOperator
from neuralqx.operator import ScaledOperator
from neuralqx.operator import Squared
from neuralqx.operator import SumOfSquares
from neuralqx.operator import SumOperator
from neuralqx.operator import VertexSum
from neuralqx.operator import penalty_expectation_gradient
from neuralqx.operator import penalty_expectation_value
from neuralqx.operator import penalty_is_linear
from neuralqx.operator import penalty_linear_scale
from neuralqx.operator import penalty_local_value_coefficients

from ..reference import A
from ..reference import B
from ..reference import C
from ..reference import MatrixRows
from ..reference import assemble
from ..reference import levels
from ..reference import matrices


@pytest.mark.installed_wheel
@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "expression",
    [
        "sum",
        "difference",
        "right-difference",
        "sum-start",
        "negate",
        "scale-left",
        "scale-right",
        "AB",
        "BA",
        "cube",
        "commutator",
        "anticommutator",
        "nested",
        "vertex",
        "weighted-product",
        "singleton-product",
        "weighted-sum",
        "reverse-adjoint",
        "zero",
    ],
)
def test_composed_rows_and_conjugate_transposes(expression):
    a, b, c = matrices()
    cases = {
        "sum": (a + b, A + B),
        "difference": (a - b, A - B),
        "right-difference": (0 - a, -A),
        "sum-start": (sum((a, b, c)), A + B + C),
        "negate": (-a, -A),
        "scale-left": (0.5j * a, 0.5j * A),
        "scale-right": (a * (-0.5j), A * (-0.5j)),
        "AB": (a @ b, A @ B),
        "BA": (b @ a, B @ A),
        "cube": (a**3, np.linalg.matrix_power(A, 3)),
        "commutator": ((a @ b) - (b @ a), A @ B - B @ A),
        "anticommutator": ((a @ b) + (b @ a), A @ B + B @ A),
        "nested": ((a - 1j * b) @ (b + c), (A - 1j * B) @ (B + C)),
        "vertex": (
            VertexSum((a, c), coefficients=(2, -1j), vertices=(3, 7)),
            2 * A - 1j * C,
        ),
        "weighted-product": (
            ProductOperator((a, b, c), coefficient=-2j),
            -2j * A @ B @ C,
        ),
        "singleton-product": (ProductOperator((c,), coefficient=2), 2 * C),
        "weighted-sum": (SumOperator((a, c), coefficients=2j), 2j * (A + C)),
        "reverse-adjoint": ((a @ b).adjoint, B.conj().T @ A.conj().T),
        "zero": (0 * a, 0 * A),
    }
    op, expected = cases[expression]
    basis = jnp.arange(3, dtype=jnp.int32)[:, None]
    for action, matrix in [(op, expected), (op.adjoint, expected.conj().T)]:
        targets, amps = jax.jit(lambda h, x: h.get_conn_padded(x, use_streaming=False))(
            action, basis
        )
        np.testing.assert_array_equal(assemble(targets, amps, 3), matrix)
        np.testing.assert_array_equal(action.to_dense(), matrix)
    if expression == "vertex":
        assert op.adjoint.vertices == (3, 7)


@pytest.mark.parametrize(
    "coefficient,hermitian", [(0, True), (-0.2, True), (1 + 0j, True), (1j, False)]
)
def test_hermiticity_depends_on_parent_and_scalar(coefficient, hermitian):
    a, _, c = matrices()
    for op in [
        ScaledOperator(c, coefficient),
        SumOperator((c, c), coefficients=coefficient),
        ProductOperator((c,), coefficient=coefficient),
        PenaltyCost(c, coefficient),
    ]:
        assert bool(op.is_hermitian) == hermitian
    assert not (coefficient * a).is_hermitian
    assert not (c @ a).is_hermitian
    assert Squared(a).is_hermitian and Squared(a).adjoint.is_hermitian


@pytest.mark.parametrize("cls", [ProductOperator, SumOperator, SumOfSquares])
def test_operators_in_a_group_have_one_common_domain(cls):
    a, _, _ = matrices()
    different = MatrixRows(levels(2), jnp.eye(2))
    for parents, error in [
        ([], ValueError),
        ([a, 1], TypeError),
        ([a, different], ValueError),
    ]:
        with pytest.raises(error):
            cls(parents)
    assert cls(iter([a])).hilbert == a.hilbert


@pytest.mark.parametrize("vertices", [(), (1, 1), (None, 2)])
def test_vertex_sum_rejects_ambiguous_assignments(vertices):
    a, b, _ = matrices()
    with pytest.raises(ValueError):
        VertexSum((a, b), vertices=vertices)


def test_separate_squares_retain_each_parent_and_its_order():
    a, b, c = matrices()
    sa, sb, sc = (x.squared() for x in (a, b, c))
    for grouped, order in [
        (sa + sb + sc, (a, b, c)),
        (sc + (sa + sb), (c, a, b)),
        ((sa + sb) + (sc + sa), (a, b, c, a)),
    ]:
        assert len(grouped) == len(order)
        assert all(w.operator is p for w, p in zip(grouped, order, strict=True))
        assert grouped.adjoint is grouped
        assert sum([grouped]) is grouped
        assert grouped.dtype == a.dtype and not grouped.is_diagonal
        with pytest.raises(TypeError):
            _ = grouped + a
        with pytest.raises(TypeError):
            _ = 1 + grouped
    assert sum([sa]) is sa
    with pytest.raises(TypeError):
        _ = sa + b


def test_wrapper_construction_and_operator_arithmetic_reject_undefined_operations():
    a, b, c = matrices()
    with pytest.raises(TypeError, match="Expected an AbstractOperator"):
        Squared("matrix")
    for call in [
        lambda: ScaledOperator(2, a),
        lambda: InverseExpectationCost(a),
        lambda: a + [a],  # noqa: RUF005 - exercise the operator's addition protocol
        lambda: a**0,
        lambda: a @ 3,
        lambda: 3 @ a,
        lambda: 3 - a,
        lambda: 3 + a,
        lambda: a - [b],
        lambda: a * object(),
        lambda: object() * a,
        lambda: 1 + a.squared(),
    ]:
        with pytest.raises((TypeError, ValueError)):
            call()
    for call in [
        lambda: ScaledOperator(a, [1, 2]),
        lambda: SumOperator((a, b), coefficients=[1]),
        lambda: PenaltyCost(c, [2]),
    ]:
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("factor", [-2.0, 0.0, 0.75])
def test_penalty_protocol_and_affine_local_estimator(factor):
    _, _, c = matrices()
    for op in [
        PenaltyCost(c, factor),
        InverseExpectationCost(c, factor=factor, alpha=1.0, eps=0.25),
    ]:
        assert op.cost_operator is c and op.adjoint is op
        mean = 1.75
        linear = type(op) is PenaltyCost
        expected = factor * mean if linear else factor / (1.25 + mean) ** 2
        derivative = factor if linear else -2 * factor / (1.25 + mean) ** 3
        assert penalty_is_linear(op) == linear
        if linear:
            np.testing.assert_allclose(penalty_linear_scale(op), factor)
        np.testing.assert_allclose(penalty_expectation_value(op, mean), expected)
        np.testing.assert_allclose(penalty_expectation_gradient(op, mean), derivative)
        scale, shift = penalty_local_value_coefficients(op, mean)
        np.testing.assert_allclose(scale, derivative)
        np.testing.assert_allclose(scale * mean + shift, expected, rtol=3e-6, atol=2e-7)
