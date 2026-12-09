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


"""Numerical pullback and coordinate contracts for the four real/complex signatures."""

import warnings

import jax.numpy as jnp
import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.jax import differentiation as diff
from neuralqx.jax import tree


@jax.jit
def mixed_force(x, z):
    def energy(real, complex_):
        psi = jnp.stack([jnp.exp(real + complex_), jnp.exp(-real + 0.5j * complex_)])
        hpsi = jnp.stack([psi[0] + 0.4j * psi[1], -0.4j * psi[0] - 0.8 * psi[1]])
        return (jnp.vdot(psi, hpsi) / jnp.vdot(psi, psi)).real

    _, pull = diff.vjp(energy, x, z, conjugate=True)
    return pull(1.0)


@pytest.mark.hypothesis
@pytest.mark.jaxjit
@given(
    st.tuples(
        *(st.floats(-1.0, 1.0, width=32, allow_subnormal=False) for _ in range(3))
    )
)
def test_mixed_parameter_force_matches_dense_rayleigh_quotient_in_every_real_coordinate(
    point,
):
    def dense(coords):
        r, u, v = coords
        z = u + 1j * v
        psi = np.exp([r + z, -r + 0.5j * z])
        h = np.array([[1.0, 0.4j], [-0.4j, -0.8]])
        return (np.vdot(psi, h @ psi) / np.vdot(psi, psi)).real

    p = np.asarray(point, dtype=np.float64)
    steps = 1e-5 * np.eye(3)
    expected = [(dense(p + s) - dense(p - s)) / 2e-5 for s in steps]
    r, z = mixed_force(jnp.asarray(point[0]), jnp.asarray(point[1] + 1j * point[2]))
    np.testing.assert_allclose([r, z.real, z.imag], expected, atol=8e-7, rtol=3e-6)


@pytest.mark.jaxjit
@pytest.mark.parametrize("complex_input", [False, True])
@pytest.mark.parametrize("complex_output", [False, True])
@pytest.mark.parametrize("complex_cotangent", [False, True])
@pytest.mark.parametrize("conjugate", [False, True])
@pytest.mark.parametrize("aux", [False, True])
def test_pullback_matches_explicit_coordinate_jacobian(
    complex_input, complex_output, complex_cotangent, conjugate, aux
):
    x = np.array([0.3, -0.5])
    if complex_input:
        x = x + 1j * np.array([0.6, -0.1])
    matrix = np.array([[1.1 + 0.3j, -0.2j], [-0.4 + 0.1j, 0.8 - 1.3j]])
    anti = np.array([[0.3j, -0.7], [0.2, 0.1 + 0.2j]])
    cot = np.array([0.5, -0.9]) + (
        1j * np.array([0.2, 0.7]) if complex_cotangent else 0
    )

    def evaluate(z):
        value = jnp.asarray(matrix) @ z + jnp.asarray(anti) @ z.conj()
        value = value if complex_output else value.real
        return (value, z.real.sum()) if aux else value

    @jax.jit
    def contract(z, c):
        result = diff.vjp(evaluate, z, conjugate=conjugate, has_aux=aux)
        return result[0], result[1](c)[0], result[2] if aux else 0

    value, pull, extra = contract(jnp.asarray(x), jnp.asarray(cot))
    expected_value = matrix @ x + anti @ x.conj()
    np.testing.assert_allclose(
        value, expected_value if complex_output else expected_value.real, atol=3e-7
    )
    if aux:
        np.testing.assert_allclose(extra, x.real.sum(), atol=2e-7)
    dx, dy = matrix + anti, 1j * (matrix - anti)
    if not complex_output:
        dx, dy = dx.real, dy.real
    if complex_input and complex_output:
        expected = (cot @ dx).real - 1j * (cot @ dy).real
    elif complex_input:
        expected = cot @ dx - 1j * (cot @ dy)
    else:
        expected = cot @ dx
    np.testing.assert_allclose(
        pull, expected.conj() if conjugate else expected, atol=4e-7
    )


@pytest.mark.jaxjit
def test_integer_primal_preserves_float0_and_shares_one_model_trace():
    calls = []

    def wave(x, labels):
        calls.append(None)
        return jnp.sum(x * labels) * (1 + 2j), x.shape[0]

    value, pullback, aux = diff.vjp(
        wave, jnp.ones(2), jnp.array([2, 5]), has_aux=True, conjugate=True
    )
    for cot in (1, 1j):
        dx, di = pullback(cot)
        np.testing.assert_array_equal(dx, np.conj(cot * (1 + 2j) * np.array([2, 5])))
        assert di.dtype == jax.dtypes.float0
    assert value == 7 + 14j and aux == 2 and len(calls) == 1


@pytest.mark.parametrize(
    "params,output,expected",
    [
        (1.0, False, "real"),
        (1.0, True, "complex"),
        (1j, False, "real"),
        (1j, True, "complex"),
    ],
)
def test_mode_inference_warns_only_for_undeclared_complex_models(
    params, output, expected
):
    def model(p):
        return p * (1 + 2j) if output else jnp.real(p)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert diff.resolve_differentiation_mode(model, params) == expected
    assert [w.category for w in caught] == (
        [diff.HolomorphicUndeclaredWarning]
        if output and np.iscomplexobj(params)
        else []
    )
    for options in ({"warn": False}, {"holomorphic": False}, {"mode": expected}):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert (
                diff.resolve_differentiation_mode(model, params, **options) == expected
            )


@pytest.mark.parametrize("options", [{"mode": "holomorphic"}, {"holomorphic": True}])
def test_holomorphic_calculus_requires_every_trainable_coordinate_and_output_to_be_complex(
    options,
):
    assert (
        diff.resolve_differentiation_mode(lambda p: p[0] * p[1], (1j, 2j), **options)
        == "holomorphic"
    )
    for p in ((1.0, 2.0), (1j, 2.0)):
        with pytest.raises(ValueError, match="complex parameters"):
            diff.resolve_differentiation_mode(lambda p: p[0] * p[1], p, **options)
    with pytest.raises(ValueError, match="complex model output"):
        diff.resolve_differentiation_mode(jnp.abs, 1j, **options)


@pytest.mark.parametrize(
    "options", [{"mode": "unknown"}, {"mode": "complex", "holomorphic": False}]
)
def test_invalid_mode_is_rejected(options):
    with pytest.raises(ValueError):
        diff.resolve_differentiation_mode(jnp.sin, 2, **options)


@pytest.mark.jaxjit
def test_real_coordinates_reconstruct_modified_nested_tree_and_preserve_layout():
    original = {"a": [jnp.array([1 + 2j, 3 - 1j]), None], "b": (jnp.array(-2.0),)}
    coords, rebuild = diff.split_tree_to_real(original)
    np.testing.assert_array_equal(coords[0], [1, 3])
    np.testing.assert_array_equal(coords[1], [2, -1])
    assert diff.real_coordinate_size(original) == 5 and tree.tree_size(original) == 3
    assert tree.tree_any_complex(original) and tree.tree_all_real(coords)
    restored = jax.jit(rebuild)(tuple(2 * v for v in coords))
    assert jax.tree.structure(restored) == jax.tree.structure(original)
    for actual, expected in zip(
        jax.tree.leaves(restored), jax.tree.leaves(original), strict=True
    ):
        np.testing.assert_array_equal(actual, 2 * expected)
    for incompatible in (coords[:-1], (*coords, coords[-1])):
        with pytest.raises(ValueError, match="incompatible"):
            rebuild(incompatible)
    empty, undo = diff.split_tree_to_real({})
    assert empty == () and undo(empty) == {} and diff.real_coordinate_size({}) == 0


@pytest.mark.jaxjit
@pytest.mark.parametrize("coefficient", [0.25, -2, 1.5j])
def test_tree_algebra_obeys_leafwise_scalar_promotion(coefficient):
    x = {"a": jnp.array([1, 3]), "b": (jnp.array([2.0 + 1j]),)}
    y = jax.tree.map(lambda v: v + 1, x)
    result = tree.tree_axpy(coefficient, x, y)
    compiled = jax.jit(tree.tree_axpy)(coefficient, x, y)
    for eager, traced in zip(
        jax.tree.leaves(result), jax.tree.leaves(compiled), strict=True
    ):
        np.testing.assert_array_equal(eager, traced)
    for got, a, b in zip(
        jax.tree.leaves(result), jax.tree.leaves(x), jax.tree.leaves(y), strict=True
    ):
        np.testing.assert_allclose(got, coefficient * np.asarray(a) + np.asarray(b))
    conj = tree.tree_conj(x)
    np.testing.assert_array_equal(conj["b"][0], [2 - 1j])
    cast = tree.tree_cast_like({"value": jnp.array([2.25])}, {"value": jnp.array(1j)})
    assert cast["value"].dtype == jnp.asarray(1j).dtype
