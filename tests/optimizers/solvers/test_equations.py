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


"""Independent residuals, minimum-norm solutions, spectra, and matrix-free Krylov methods."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.optimizer import DenseLinearOperator
from neuralqx.optimizer import LinearOperator
from neuralqx.optimizer import solver


def positive_matrix(complex_values):
    a = np.array([[1.0, -2.0, 0.5], [0.6, 1.3, -0.4], [-0.3, 0.8, 0.9]])
    if complex_values:
        a = a + 1j * np.array([[0.3, 0.4, 0.2], [-0.8, 0, 0.4], [0, -0.8, 0.4]])
    return a.conj().T @ a + np.diag([0.8, 1.5, 0.4])


@pytest.mark.parametrize(
    "method,kwargs",
    [
        (solver.solve, {}),
        (solver.cholesky, {"lower": True}),
        (solver.cholesky, {"lower": False}),
        (solver.pinv, {}),
        (solver.pinv_smooth, {"rtol_smooth": 0.0}),
        (solver.auto, {}),
    ],
)
@pytest.mark.parametrize("form", ["array", "operator"])
@pytest.mark.parametrize("tree", [False, True])
@pytest.mark.parametrize("complex_values", [False, True])
def test_direct_solutions_obey_original_linear_equation(
    method, kwargs, form, tree, complex_values
):
    a = positive_matrix(complex_values)
    b = np.array([0.5, -1.0, 3.0])
    if complex_values:
        b = b + 1j * b[::-1]
    matrix = jnp.asarray(a)
    op = matrix if form == "array" else DenseLinearOperator(matrix=matrix)
    rhs = (
        {"a": jnp.asarray(b[:2]), "b": (jnp.asarray(b[2]),)} if tree else jnp.asarray(b)
    )
    result, info = method(op, rhs, **kwargs)
    assert jax.tree.structure(result) == jax.tree.structure(rhs)
    flat = np.concatenate([np.ravel(v) for v in jax.tree.leaves(result)])
    np.testing.assert_allclose(a @ flat, b, rtol=3e-5, atol=6e-6)
    np.testing.assert_allclose(flat, np.linalg.solve(a, b), rtol=3e-5, atol=3e-6)
    assert info["method"] == method.__name__


@pytest.mark.parametrize("form", ["array", "operator"])
@pytest.mark.parametrize(
    "spectrum", [[0.0, 0.0, 0.0], [-2.0, 0.0, 4.0], [1e-4, 2.0, 4.0], [-4.0, -0.5, 2.0]]
)
@pytest.mark.parametrize("rtol,smooth", [(0.0, 0.0), (0.125, 0.0), (0.05, 0.4)])
def test_spectral_filter_and_rank_diagnostics(form, spectrum, rtol, smooth):
    eigen = np.array(spectrum)
    # A signed permutation with complex phases preserves exact null eigenvalues.
    u = np.array([[0, 1j, 0], [0, 0, -1], [1, 0, 0]])
    a = u @ np.diag(eigen) @ u.conj().T
    b = np.array([0.7 + 2j, -1j, 1.0])
    op = (
        jnp.asarray(a)
        if form == "array"
        else DenseLinearOperator(matrix=jnp.asarray(a))
    )
    x, info = solver.pinv_smooth(
        op, jnp.asarray(b), rtol=rtol, rtol_smooth=smooth, return_eigvals=True
    )
    scale = max(abs(eigen))
    rel = abs(eigen) / (scale or 1)
    keep = rel > rtol
    inv = np.zeros_like(eigen)
    inv[keep] = 1 / eigen[keep] / (1 + (smooth / rel[keep]) ** 6)
    np.testing.assert_allclose(x, u @ (inv * (u.conj().T @ b)), rtol=4e-5, atol=1e-6)
    np.testing.assert_allclose(info["evals"], sorted(eigen), atol=1e-6)
    assert info["eval_min"] == pytest.approx(min(eigen), abs=1e-6)
    assert info["eval_max"] == pytest.approx(max(eigen), abs=1e-6)
    assert int(info["rank"]) == sum(keep)
    expected_cond = scale / min(abs(eigen[eigen != 0])) if scale else np.inf
    assert float(info["cond_number"]) == pytest.approx(expected_cond, rel=1e-6)
    y, _ = solver.pinv(op, jnp.asarray(b), rtol=rtol)
    hard = np.zeros_like(eigen)
    hard[keep] = 1 / eigen[keep]
    np.testing.assert_allclose(y, u @ (hard * (u.conj().T @ b)), rtol=4e-5, atol=2e-6)


@pytest.mark.parametrize("form", ["operator", "array", "callable", "partial"])
@pytest.mark.parametrize("algorithm", ["cg", "gmres-batched", "gmres-incremental"])
@pytest.mark.parametrize("preconditioned", [False, True])
def test_krylov_methods_solve_without_requiring_dense_materialization(
    form, algorithm, preconditioned
):
    a = positive_matrix(True)
    if algorithm != "cg":
        a[0, 2] += 1.7j
    b = np.array([1 + 0.1j, -0.4j, 1.2])
    matrix = jnp.asarray(a)

    def matvec(v):
        return matrix @ v

    op = {
        "operator": DenseLinearOperator(matrix=matrix),
        "array": matrix,
        "callable": matvec,
        "partial": jax.tree_util.Partial(matvec),
    }[form]
    inverse_diagonal = jnp.asarray(1 / np.diag(a))
    m = (lambda v: inverse_diagonal * v) if preconditioned else None
    opts = {"M": m, "x0": jnp.full(3, 0.1 + 0j), "tol": 1e-6, "maxiter": 20}
    if algorithm == "cg":
        x, info = solver.cg(op, jnp.asarray(b), **opts)
    else:
        x, info = solver.gmres(
            op, jnp.asarray(b), restart=3, solve_method=algorithm.split("-")[1], **opts
        )
    np.testing.assert_allclose(a @ x, b, rtol=2e-5, atol=2e-5)
    assert info["method"] == algorithm.split("-")[0]


@pytest.mark.parametrize("method", [solver.cg, solver.gmres])
def test_matrix_free_pytree_with_exact_left_preconditioner(method):
    diagonal = {"s": jnp.array(2.0), "v": jnp.array([3.0, 7.0])}
    rhs = {"s": jnp.array(5.0), "v": jnp.array([6.0, -7.0])}

    def action(v):
        return jax.tree.map(lambda a, x: a * x, diagonal, v)

    def inverse(v):
        return jax.tree.map(lambda a, x: x / a, diagonal, v)

    x, _ = method(action, rhs, M=inverse, maxiter=2)
    for result, expected in zip(
        jax.tree.leaves(x), jax.tree.leaves(inverse(rhs)), strict=True
    ):
        np.testing.assert_allclose(result, expected, rtol=3e-6)


@pytest.mark.parametrize("form", ["matmul", "callable", "mixed-partial"])
def test_gmres_reads_the_current_coefficients_of_an_opaque_python_operator(form):
    class Matrix:
        shape = (3, 3)

        def __matmul__(self, vector):
            return self.values @ vector

    operator = Matrix()
    b = jnp.array([0.5, 1.0, -2.0])
    apply = {
        "matmul": operator,
        "callable": lambda x: operator @ x,
        "mixed-partial": jax.tree_util.Partial(
            lambda factor, x: factor * (operator @ x), 1.0
        ),
    }[form]
    for diag in ([1.0, 2.0, 4.0], [2.0, 8.0, 1.0]):
        operator.values = jnp.diag(jnp.asarray(diag))
        x, info = solver.gmres(apply, b, x0=b, restart=3)
        np.testing.assert_allclose(x, np.asarray(b) / diag, atol=3e-6)
        assert int(info["info"]) == 0


@pytest.mark.parametrize("role", ["operator", "preconditioner"])
@pytest.mark.parametrize("form", ["array", "matmul", "unsupported"])
def test_gmres_validates_linear_maps_before_iterating(role, form):
    class Rectangular:
        shape = (2, 3)

        def __matmul__(self, vector):
            raise AssertionError("a rectangular map cannot define this linear system")

    invalid = {
        "array": jnp.ones((2, 3)),
        "matmul": Rectangular(),
        "unsupported": object(),
    }[form]
    error, message = (
        (TypeError, "linear operator")
        if form == "unsupported"
        else (ValueError, "square")
    )
    op, m = (invalid, None) if role == "operator" else (jnp.eye(3), invalid)
    with pytest.raises(error, match=message):
        solver.gmres(op, jnp.ones(3), M=m)


@pytest.mark.parametrize(
    "method",
    [
        solver.cg,
        solver.gmres,
        solver.cholesky,
        solver.pinv,
        solver.pinv_smooth,
        solver.solve,
        solver.auto,
    ],
)
def test_callable_configuration_and_argument_contract(method):
    with pytest.raises(TypeError, match="both"):
        method(rhs=jnp.ones(2))
    with pytest.raises(TypeError, match="both"):
        method(jnp.eye(2))
    configured = method()
    x, info = configured(jnp.eye(2), jnp.array([-0.7, 0.3]))
    np.testing.assert_allclose(x, [-0.7, 0.3], atol=2e-6)
    assert info["method"] == method.__name__


def test_dense_shifts_preserve_operator_and_use_identity_in_tree_coordinates():
    a = jnp.array([[2.0, 0.5], [-0.5, 3.0]])
    op = DenseLinearOperator(matrix=a)
    adjusted = (op + 0.2) + 0.3
    tree = {"x": jnp.array(2.0), "y": jnp.array(1.0)}
    np.testing.assert_array_equal(op.to_dense(), a)
    np.testing.assert_allclose(adjusted.to_dense(), a + 0.5 * jnp.eye(2))
    np.testing.assert_allclose(
        list(adjusted(tree).values()), (a + 0.5 * jnp.eye(2)) @ jnp.array([2.0, 1.0])
    )
    assert "(2, 2)" in repr(adjusted)
    with pytest.raises(NotImplementedError):
        LinearOperator().to_dense()
    with pytest.raises(NotImplementedError):
        LinearOperator() @ jnp.zeros(1)


@pytest.mark.parametrize("invalid", [np.nan, np.inf, -np.inf, None])
def test_fallback_inspects_all_leaves_and_preserves_solver_diagnostics(invalid):
    calls = []

    def primary(a, b, **options):
        calls.append(("first", options))
        return {
            "head": jnp.ones(1),
            "tail": jnp.asarray([0.0 if invalid is None else invalid]),
        }, "first-info"

    def recover(a, b, **options):
        calls.append(("second", options))
        return b, "second-info"

    rhs = {"head": jnp.ones(1), "tail": jnp.ones(1)}
    x, info = solver.nan_fallback(primary, recover)(None, rhs, x0=4, tol=0.03)
    assert info["solver_fallback"] == (invalid is not None)
    assert info["primary"] == "first-info"
    if invalid is None:
        assert len(calls) == 1 and float(x["tail"][0]) == 0
    else:
        assert x is rhs and info["fallback"] == "second-info"
        assert calls[0][1] == calls[1][1] == {"x0": 4, "tol": 0.03}
