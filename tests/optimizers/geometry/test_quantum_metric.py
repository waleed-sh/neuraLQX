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


"""Independent covariance, fidelity curvature, null modes, and metric actions."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.optimizer import QGTJacobianDense
from neuralqx.optimizer import QGTOnTheFly
from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver

from .reference import LABELS
from .reference import WEIGHTS
from .reference import F
from .reference import G
from .reference import U
from .reference import V
from .reference import Z
from .reference import covariance
from .reference import pack
from .reference import state_for
from .reference import unpack


@pytest.mark.installed_wheel
@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("chunk", [None, 4])
def test_centered_quantum_metric_all_coordinates(build, mode, weighted, chunk):
    state = state_for(mode)
    weights = WEIGHTS if weighted else None
    operator = build(
        state, sample_weights=weights, mode=mode, chunk_size=chunk, diag_shift=0.17
    )
    target = covariance(mode, weights=weights, shift=0.17)
    matrix = np.asarray(operator.to_dense())
    tolerance = 32 * np.finfo(matrix.real.dtype).eps
    np.testing.assert_allclose(matrix, target, rtol=tolerance, atol=tolerance)
    np.testing.assert_allclose(matrix, matrix.conj().T, rtol=tolerance, atol=tolerance)
    assert np.linalg.eigvalsh(matrix).min() >= 0.17 - tolerance
    x = np.arange(len(matrix)) * 0.3 - 0.7
    if mode == "holomorphic":
        x = x + 1j * x[::-1]
    result = operator @ pack(x, mode)
    np.testing.assert_allclose(
        unpack(result, mode), target @ x, rtol=tolerance, atol=tolerance
    )
    np.testing.assert_allclose(
        jax.jit(lambda v: operator @ v)(jnp.asarray(x)),
        target @ x,
        rtol=tolerance,
        atol=tolerance,
    )
    assert operator.n_parameters == len(target) and mode in repr(operator)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
def test_normalized_wavefunction_fidelity_predicts_metric(build, mode):
    state = state_for(mode)
    labels = np.arange(4, dtype=np.int32)[:, None]
    direction = (
        np.array([0.23, -0.43])
        if mode == "real"
        else np.array([0.23 + 0.31j, -0.43 + 0.17j])
    )

    def psi(step):
        z = (Z.real if mode == "real" else Z) + step * direction
        if mode == "real":
            logs = z[0] * U + z[1] * V
        elif mode == "holomorphic":
            logs = z[0] * F + z[1] * G
        else:
            logs = z[0] * F + z[1].conj() * G + 0.3 * abs(z[0]) ** 2 * V
        values = np.exp(logs)
        return values / np.linalg.norm(values)

    base = psi(0.0)
    h = 1e-4
    loss = sum(1 - abs(np.vdot(base, psi(step))) ** 2 for step in (h, -h)) / (2 * h**2)
    op = build(
        state,
        samples=jnp.asarray(labels),
        sample_weights=jnp.asarray(abs(base) ** 2),
        mode=mode,
    )
    d = np.r_[direction.real, direction.imag] if mode == "complex" else direction
    assert np.vdot(d, op @ jnp.asarray(d)).real == pytest.approx(
        loss, rel=1e-5, abs=8e-7
    )


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
def test_repetition_weight_rescaling_and_sample_reordering_preserve_metric(build, mode):
    state = state_for(mode)
    target = covariance(mode, weights=WEIGHTS)
    labels = LABELS.ravel()[::-1, None].copy()
    weights = WEIGHTS.ravel()[::-1].copy()
    for x, w in [
        (labels, weights * 9),
        (np.repeat(labels, weights.astype(int), axis=0), None),
    ]:
        op = build(state, samples=jnp.asarray(x), sample_weights=w, mode=mode)
        np.testing.assert_allclose(op.to_dense(), target, atol=3e-6)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
def test_one_supported_configuration_has_only_regularizer(build, mode):
    op = build(
        state_for(mode), mode=mode, sample_weights=jnp.array([[2.0, 0, 0], [0, 0, 0]])
    )
    original = np.asarray(op.to_dense())
    np.testing.assert_allclose(original, 0, atol=1e-6)
    np.testing.assert_allclose(
        (op + 0.4).to_dense(), 0.4 * np.eye(op.n_parameters), atol=1e-6
    )
    np.testing.assert_array_equal(op.to_dense(), original)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
@pytest.mark.parametrize("method", [solver.cg, solver.gmres])
def test_matrix_free_solve_fulfils_shifted_normal_equations(build, mode, method):
    state = state_for(mode)
    op = build(state, mode=mode, sample_weights=WEIGHTS, diag_shift=0.3, chunk_size=4)
    gram = covariance(mode, weights=WEIGHTS, shift=0.3)
    rhs = np.linspace(-0.2, 0.8, len(gram))
    if mode == "holomorphic":
        rhs = rhs + 1j * rhs[::-1]
    out, info = op.solve(
        method, pack(rhs, mode), x0=pack(rhs * 0.0, mode), tol=1e-6, maxiter=30
    )
    solution = unpack(out, mode)
    np.testing.assert_allclose(gram @ solution, rhs, rtol=1e-4, atol=2e-5)
    assert info["method"] == method.__name__


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize(
    "weights,message",
    [
        (np.ones(6), "match"),
        (np.zeros((2, 3)), "nonzero"),
        (np.full((2, 3), -1.0), "nonnegative"),
        (np.full((2, 3), np.nan), "finite"),
        (np.full((2, 3), np.inf), "finite"),
    ],
)
def test_invalid_measures_fail_before_solving(build, weights, message):
    with pytest.raises(ValueError, match=message):
        build(state_for("real"), sample_weights=weights)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
def test_invalid_coordinate_size_and_scale(build):
    state = state_for("real")
    for scale in (jnp.ones(2), 1.0j):
        with pytest.raises(ValueError, match="diag_scale"):
            build(state, diag_scale=scale)
    op = build(state, mode="real")
    for vector in (jnp.zeros((1, 2)), jnp.zeros(1)):
        with pytest.raises(ValueError, match=r"rank-1|parameter size"):
            op @ vector


def test_invalid_qgt_construction_and_tree_structure():
    state = state_for("real")
    base = dict(framework=state.framework, parameters=state.parameters)
    with pytest.raises(ValueError, match="requires samples"):
        QGTOnTheFly(**base)
    with pytest.raises(ValueError, match="mode"):
        QGTOnTheFly(**base, samples=state.samples, mode="phase")
    with pytest.raises(ValueError, match="rank-2"):
        QGTJacobianDense(jacobian=jnp.ones(2))
    with pytest.raises(ValueError, match="mode"):
        QGTJacobianDense(jacobian=jnp.eye(2), mode="phase")
    op = qgt_onthefly(state, mode="real")
    with pytest.raises(ValueError, match="structure"):
        op @ {"different": jnp.ones(2)}
