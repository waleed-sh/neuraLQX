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


"""PSD filtering and the precision actually used by compiled decompositions."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.optimizer import QGTJacobianDense
from neuralqx.optimizer import solver


@pytest.mark.parametrize(
    "dtype", [jnp.float32, jnp.float64, jnp.complex64, jnp.complex128]
)
def test_psd_cutoff_uses_positive_edge_and_real_eigensolver_precision(dtype):
    with jax.enable_x64(True):
        eps = np.finfo(dtype).eps
        spectrum = [-1e5, -0.1, 0.0, eps / 2, eps, 2 * eps, 1.0]
        a = jnp.diag(jnp.asarray(spectrum, dtype))
        b = jnp.ones(len(spectrum), dtype)
        x, info = solver.pinv_smooth(
            a, b, psd=True, rtol=0.0, rtol_smooth=0.0, return_eigvals=True
        )
        assert x.dtype == dtype and int(info["rank"]) == 2
        np.testing.assert_allclose(
            x, [0.0, 0.0, 0.0, 0.0, 0.0, 1 / (2 * eps), 1.0], rtol=1e-6
        )
        np.testing.assert_allclose(info["evals"], spectrum)
        assert float(info["cond_number"]) == pytest.approx(1 / (2 * eps))


@pytest.mark.parametrize("spectrum", [[0.0, 0.0], [-2.0, -1.0], [-3.0, 0.0]])
def test_empty_psd_spectrum_does_not_invert_discarded_modes(spectrum):
    a = jnp.diag(jnp.asarray(spectrum))
    with jax.debug_nans(True):
        x, info = solver.pinv_smooth(
            a, jnp.ones(2), psd=True, rtol=0.0, rtol_smooth=0.0
        )
    np.testing.assert_array_equal(x, 0)
    assert int(info["rank"]) == 0 and np.isinf(info["cond_number"])


@pytest.mark.parametrize(
    "method",
    [
        solver.pinv_smooth,
        partial(solver.pinv_smooth, rtol=0.0),
        solver.auto(dense_solver=solver.pinv_smooth(rtol=0.0)),
    ],
)
def test_qgt_dispatch_preserves_psd_filter_in_real_coordinates_of_complex_parameters(
    method,
):
    q = QGTJacobianDense(
        jacobian=jnp.diag(jnp.array([1.0, 1.0e-4], jnp.float32)),
        parameters={"w": jnp.array([1.0j], jnp.complex64)},
        mode="complex",
    )
    rhs = {"w": jnp.asarray([1.0 + 1.0j], jnp.complex64)}
    x, _ = q.solve(method, rhs)
    np.testing.assert_allclose(x["w"], [1.0 + 0.0j], atol=1e-6)
    y, _ = q.solve(solver.pinv_smooth(psd=False), rhs)
    np.testing.assert_allclose(y["w"], [1.0 + 1.0e8j], rtol=1e-6)


def _decompositions(expr):
    for eqn in expr.eqns:
        if eqn.primitive.name in ("cholesky", "eigh"):
            yield eqn.primitive.name, eqn.invars[0].aval.dtype
        for nested in jax.tree.leaves(eqn.params):
            nested = getattr(nested, "jaxpr", nested)
            if hasattr(nested, "eqns"):
                yield from _decompositions(nested)


@pytest.mark.parametrize(
    "dtype", [jnp.float32, jnp.complex64, jnp.float64, jnp.complex128]
)
@pytest.mark.parametrize(
    "method,name", [(solver.cholesky, "cholesky"), (solver.pinv_smooth, "eigh")]
)
def test_factorization_operands_match_metric_precision_even_with_double_damping(
    dtype, method, name
):
    with jax.enable_x64(True):

        def step(J, b, damping):
            op = QGTJacobianDense(
                jacobian=J,
                mode="holomorphic" if jnp.iscomplexobj(J) else "real",
                diag_shift=damping,
                diag_scale=damping,
            )
            return op.solve(method, b)[0]

        expr = jax.make_jaxpr(step)(
            jnp.eye(3, dtype=dtype),
            jnp.ones(3, dtype=dtype),
            jnp.asarray(0.1, dtype=jnp.float64),
        )
        observed = list(_decompositions(expr.jaxpr))
        assert observed and all(item == (name, dtype) for item in observed)


def test_complex_psd_filter_matches_rotated_spectral_reference_and_scale_covariance():
    rng = np.random.default_rng(11)
    u, _ = np.linalg.qr(rng.standard_normal((5, 5)) + 1j * rng.standard_normal((5, 5)))
    lam = np.array([-4.0, -0.15, 0.02, 0.1, 1.0])
    b = rng.standard_normal(5) + 1j * rng.standard_normal(5)
    matrix = (u * lam) @ u.conj().T
    filt = np.where(lam > 0.05, 1 / (lam * (1 + (0.1 / lam) ** 6)), 0)
    expected = u @ (filt * (u.conj().T @ b))
    for scale in (1e-4, 1, 1e4):
        got, info = solver.pinv_smooth(
            jnp.asarray(scale * matrix),
            jnp.asarray(scale * b),
            psd=True,
            rtol=0.05,
            rtol_smooth=0.1,
        )
        assert info["rank"] == 2
        np.testing.assert_allclose(got, expected, rtol=3e-5, atol=3e-5)


def test_sixth_order_filter_retains_representable_values_near_float32_cutoff():
    # The unscaled sixth power would overflow and silently return zero.
    lam = 2 * np.finfo(np.float32).eps
    a = jnp.diag(jnp.array([lam, 1.0], jnp.float32))
    result, info = solver.pinv_smooth(
        a, jnp.ones(2, jnp.float32), psd=True, rtol=0.0, rtol_smooth=1.0
    )
    assert info["rank"] == 2
    expected = float(lam) ** 5 / (1 + float(lam) ** 6)
    np.testing.assert_allclose(result, [expected, 0.5], atol=0, rtol=2e-6)
