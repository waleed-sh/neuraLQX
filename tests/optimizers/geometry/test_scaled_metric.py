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


"""Diagonal damping, stable centering and executable reuse for natural gradients."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.optimizer import SR
from neuralqx.optimizer import QGTJacobianDense
from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import levels

from .reference import WEIGHTS
from .reference import covariance
from .reference import pack
from .reference import state_for
from .reference import unpack


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
@pytest.mark.parametrize("weighted", [False, True])
def test_unshifted_diagonal_is_shared_by_products_and_solves(build, mode, weighted):
    state = state_for(mode)
    w = WEIGHTS if weighted else None
    metric = build(
        state,
        mode=mode,
        sample_weights=w,
        chunk_size=4,
        diag_scale=0.32,
        diag_shift=0.13,
    )
    S = covariance(mode, weights=w)
    expected = S + np.diag(0.13 + 0.32 * S.diagonal().real)
    rhs = np.linspace(-0.4, 0.9, len(S))
    if mode == "holomorphic":
        rhs = rhs + 1j * rhs[::-1]
    b = pack(rhs, mode)
    np.testing.assert_allclose(metric.to_dense(), expected, atol=3e-6)
    np.testing.assert_allclose(
        (metric + 0.21).to_dense(), expected + 0.21 * np.eye(len(S)), atol=3e-6
    )
    np.testing.assert_allclose(unpack(metric @ b, mode), expected @ rhs, atol=3e-6)
    np.testing.assert_allclose(
        jax.jit(lambda op, x: op @ x)(metric, jnp.asarray(rhs)),
        expected @ rhs,
        atol=3e-6,
    )
    for method in (solver.cg(tol=1e-6, maxiter=20), solver.pinv_smooth):
        sol, _ = metric.solve(method, b)
        np.testing.assert_allclose(expected @ unpack(sol, mode), rhs, atol=1e-5)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
def test_null_direction_only_gets_uniform_shift(build):
    state = state_for("complex")
    w = jnp.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    q = build(
        state,
        mode="complex",
        sample_weights=w,
        chunk_size=2,
        diag_shift=0.25,
        diag_scale=5.0,
    )
    b = np.arange(4.0)
    np.testing.assert_allclose(q @ jnp.asarray(b), 0.25 * b, atol=1e-6)
    np.testing.assert_allclose(q.to_dense(), np.eye(4) * 0.25, atol=1e-6)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("n_samples", [7, 11])
def test_large_common_log_derivatives_cancel_before_the_gram_product(
    build, weighted, n_samples
):
    # The common component is four orders of magnitude larger than the
    # fluctuations. A raw second-moment subtraction loses the signal.
    def apply(p, x):
        i = x[..., 0].astype(jnp.float32)
        return (1e4 + i) * p["w"][0] + (1e4 - i * i) * p["w"][1]

    state = VariationalState(
        MetropolisLocal(levels(4), n_chains=1),
        apply_fn=apply,
        parameters={"w": jnp.ones(2, jnp.float32)},
        n_samples=n_samples,
        seed=7,
    )
    # Different reduction lengths expose different float32 rounding on CPU.
    values = np.array([0, 0, 1, 2, 3, 3, 1, 2, 3, 3, 3])[:n_samples]
    state.samples = jnp.asarray(values[None, :, None])
    w = (
        np.arange(1, n_samples + 1, dtype=np.float32)
        if weighted
        else np.ones(n_samples, np.float32)
    )
    metric = build(
        state,
        mode="real",
        diag_shift=0.1,
        diag_scale=0.3,
        chunk_size=3,
        sample_weights=w[None, :] if weighted else None,
    )
    J = np.column_stack((values, -(values**2))).astype(np.float64)
    J -= np.average(J, axis=0, weights=w)
    S = J.T @ (J * w[:, None]) / w.sum()
    expected = S + np.diag(0.1 + 0.3 * np.diag(S))
    direction = jnp.asarray([1.0, -0.12], jnp.float32)
    np.testing.assert_allclose(metric.to_dense(), expected, atol=0.004)
    np.testing.assert_allclose(
        metric @ direction, expected @ np.asarray(direction), atol=0.004
    )


def test_damping_is_invariant_to_coordinate_rescaling_without_uniform_shift():
    J = jnp.array([[1.0, 2.0], [2.0, -2.0], [-3.0, 0.0]])
    factors = jnp.array([0.01, 100.0])
    b = jnp.array([1.0, -1.0])

    def solve(j, f):
        return QGTJacobianDense(jacobian=j, diag_scale=0.15).solve(solver.solve, f)[0]

    np.testing.assert_allclose(
        solve(J, b), factors * solve(J * factors, b * factors), rtol=2e-5
    )


def test_fixed_shape_dense_solve_does_not_retrace_for_new_samples_or_damping():
    traces = []

    @jax.jit
    def step(jacobian, rhs, shift, scale, tolerance):
        traces.append(True)
        metric = QGTJacobianDense(jacobian=jacobian, diag_shift=shift, diag_scale=scale)
        return metric.solve(solver.pinv_smooth, rhs, rtol=tolerance)[0]

    rng = np.random.default_rng(42)
    for i in range(5):
        J = rng.normal(size=(64, 4))
        rhs = rng.normal(size=4)
        S = J.T @ J
        scale, shift = 0.1 * i, 0.5 / (i + 1)
        result = step(J, rhs, shift, scale, 1e-6 / (i + 1))
        expected = np.linalg.solve(S + np.diag(shift + scale * np.diag(S)), rhs)
        np.testing.assert_allclose(result, expected, atol=3e-6)
    assert len(traces) == 1


def test_iterative_sr_reuses_compiled_steps_for_new_data_and_schedule_values():
    state = state_for("real")
    sr = SR(
        solver=solver.cg(tol=1e-6),
        diag_scale=lambda t: 0.1 * t,
        diag_shift=0.2,
        mode="real",
        solver_restart=True,
        chunk_size=2,
    )
    b = pack(np.array([1.0, -1.0]), "real")
    batches = [
        jnp.asarray(np.random.default_rng(i).integers(4, size=(2, 8, 1)), jnp.int32)
        for i in range(3)
    ]
    sr(state, b, step=1, samples=batches[0])
    # Guard the actual eager SR dispatch and its internal jits, not only
    # an exterior wrapper that could hide a per-step change in cache keys.
    for i, batch in enumerate(batches[1:], 2):
        with jax.no_tracing():
            out = sr(state, b, step=i, samples=batch)
        S = covariance("real", labels=np.asarray(batch[..., 0]))
        expected = S + np.diag(0.2 + 0.1 * i * np.diag(S))
        np.testing.assert_allclose(expected @ out["w"], b["w"], atol=5e-6)


def test_repeated_complex_gram_products_and_diagonal_actions_are_bitwise_equal():
    rng = np.random.default_rng(7)
    J = jnp.asarray(
        rng.normal(size=(800, 21)) + 1j * rng.normal(size=(800, 21)), jnp.complex64
    )
    q = QGTJacobianDense(jacobian=J, mode="holomorphic", diag_scale=0.3)
    v = jnp.arange(21, dtype=jnp.float32).astype(jnp.complex64)
    run = jax.jit(lambda op, x: (op @ x, op.to_dense()))
    expected = [np.asarray(a).tobytes() for a in run(q, v)]
    for _ in range(8):
        assert [np.asarray(a).tobytes() for a in run(q, v)] == expected


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
def test_compiled_measure_changes_are_dynamic_and_invalid_weights_propagate(build):
    state = state_for("real")

    @jax.jit
    def step(samples, weights, scale):
        qgt = build(
            state,
            samples=samples,
            sample_weights=weights,
            chunk_size=2,
            mode="real",
            diag_scale=scale,
            diag_shift=0.1,
        )
        return qgt @ jnp.asarray([0.3, -0.5])

    step(state.samples, WEIGHTS, 0.1)
    for w in (WEIGHTS * 4, WEIGHTS[:, ::-1]):
        with jax.no_tracing():
            got = step(state.samples, w, 0.25)
        S = covariance("real", weights=w)
        expected = S + np.diag(0.1 + 0.25 * S.diagonal())
        np.testing.assert_allclose(got, expected @ np.array([0.3, -0.5]), atol=2e-6)
    for w in (np.zeros_like(WEIGHTS), -WEIGHTS, np.full_like(WEIGHTS, np.inf)):
        assert np.all(np.isnan(step(state.samples, w, 0.25)))


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
def test_float32_metric_retains_small_diagonal_before_adding_a_large_shift(build):
    with jax.enable_x64(True):

        def apply(p, x):
            return p["w"][0] * x[..., 0].astype(jnp.float32)

        state = VariationalState(
            MetropolisLocal(levels(2), n_chains=1),
            apply_fn=apply,
            parameters={"w": jnp.ones(1, jnp.float32)},
            n_samples=4,
            seed=7,
        )
        state.samples = jnp.array([[[0], [1], [1], [0]]])
        damping = jnp.asarray(1e8, jnp.float64)
        q = build(state, mode="real", diag_shift=damping, diag_scale=damping)
        expected = np.asarray([[1.25e8]], np.float32)
        assert q.to_dense().dtype == jnp.float32
        np.testing.assert_allclose(q.to_dense(), expected, rtol=2e-6)
        result, _ = q.solve(solver.cg, {"w": jnp.ones(1, jnp.float32)})
        assert result["w"].dtype == jnp.float32
        np.testing.assert_allclose(result["w"], 1 / expected[0], rtol=2e-6)


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
def test_weight_units_do_not_change_mixed_precision_metric_or_iterative_solve(build):
    with jax.enable_x64(True):

        def apply(p, x):
            return x[..., 0].astype(jnp.float32) * p["w"][0]

        state = VariationalState(
            MetropolisLocal(levels(2), n_chains=1),
            apply_fn=apply,
            parameters={"w": jnp.ones(1, jnp.float32)},
            n_samples=4,
            seed=7,
        )
        state.samples = jnp.array([[[0], [1], [1], [0]]])
        for scale in (1e-80, 1.0, 1e80):
            w = jnp.asarray([[1, 2, 1, 0]], dtype=jnp.float64) * scale
            q = build(
                state,
                mode="real",
                diag_shift=0.1,
                diag_scale=0.5,
                chunk_size=2,
                sample_weights=w,
            )
            expected = 0.1 + 1.5 * (3 / 4) * (1 / 4)
            assert q.to_dense().dtype == jnp.float32
            np.testing.assert_allclose(q.to_dense(), expected, rtol=2e-6)
            sol, _ = q.solve(solver.cg, {"w": jnp.ones(1, jnp.float32)})
            np.testing.assert_allclose(sol["w"], 1 / expected, rtol=2e-6)
        with pytest.raises(ValueError, match="nonempty"):
            build(state, mode="real", samples=state.samples[:, :0], diag_scale=0.2)
