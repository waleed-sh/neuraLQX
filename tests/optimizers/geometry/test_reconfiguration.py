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


"""Natural-gradient steps, solver selection, warm starts, and variance reduction."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import optax
import pytest

from neuralqx.driver.optim import apply_optax_update
from neuralqx.driver.optim import cast_gradient_like_parameters
from neuralqx.optimizer import SR
from neuralqx.optimizer import DenseLinearOperator
from neuralqx.optimizer import LinearPreconditioner
from neuralqx.optimizer import QGTJacobianDense
from neuralqx.optimizer import QGTOnTheFly
from neuralqx.optimizer import identity_preconditioner
from neuralqx.optimizer import prefer_dense_qgt
from neuralqx.optimizer import qgt_auto
from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from neuralqx.vqs import expect_and_grad
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from .reference import LABELS
from .reference import WEIGHTS
from .reference import covariance
from .reference import pack
from .reference import state_for
from .reference import unpack


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize(
    "method",
    [
        solver.solve,
        solver.solve(assume_a="pos"),
        partial(solver.cholesky, lower=True),
        solver.pinv(rtol=1e-5),
        solver.auto(dense_threshold=4),
        partial(solver.auto, dense_threshold=4),
    ],
)
@pytest.mark.parametrize("warm", [False, True])
def test_direct_solve_reconstructs_real_and_imaginary_parameter_directions(
    build, method, warm
):
    state = state_for("complex")
    op = build(state, mode="complex", diag_shift=0.45, sample_weights=WEIGHTS)
    rhs = np.array([0.21, -0.37, 0.54, -0.27])
    solution, _ = op.solve(
        method, pack(rhs, "complex"), x0=pack(0.1 * rhs, "complex") if warm else None
    )
    gram = covariance("complex", weights=WEIGHTS, shift=0.45)
    np.testing.assert_allclose(gram @ unpack(solution, "complex"), rhs, atol=5e-6)


@pytest.mark.parametrize(
    "mode,coordinates", [("holomorphic", 2), ("complex", 4), ("real", 2)]
)
@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("form", ["bare", "configured", "partial"])
def test_auto_selection_uses_actual_coordinate_count_and_configured_threshold(
    mode, coordinates, offset, form
):
    state = state_for(mode)
    threshold = coordinates + offset
    fn = {
        "bare": solver.auto,
        "configured": solver.auto(dense_threshold=threshold),
        "partial": partial(solver.auto, dense_threshold=threshold),
    }[form]
    options = (
        {"solver_kwargs": {"dense_threshold": threshold}} if form == "bare" else {}
    )
    selected = qgt_auto(state, solver=fn, mode=mode, **options)
    assert isinstance(selected, QGTJacobianDense if offset >= 0 else QGTOnTheFly)
    np.testing.assert_allclose(selected.to_dense(), covariance(mode), atol=3e-6)


def test_explicit_solver_options_override_captured_options_in_both_policies():
    state = state_for("complex")
    fn = partial(solver.auto(dense_threshold=0), dense_threshold=8)
    assert prefer_dense_qgt(state, solver=fn, qgt_kwargs={"mode": "complex"})
    assert not prefer_dense_qgt(
        state,
        solver=fn,
        solver_kwargs={"dense_threshold": 3},
        qgt_kwargs={"mode": "complex"},
    )
    rhs = pack(np.array([0.4, 0.7, -0.6, 0.1]), "complex")
    sr = SR(
        solver=fn,
        diag_shift=0.3,
        solver_kwargs={"dense_threshold": 3, "tol": 1e-6},
        mode="complex",
    )
    got = sr(state, rhs)
    assert isinstance(sr.lhs, QGTOnTheFly) and sr.info["selected"] == "iterative"
    np.testing.assert_allclose(
        covariance("complex", shift=0.3) @ unpack(got, "complex"),
        unpack(rhs, "complex"),
        atol=1e-5,
    )


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("with_info", [True, False])
def test_preconditioner_rebuilds_changing_system_and_updates_warm_start_only_on_success(
    restart, with_info
):
    starts = []

    def solve(op, b, *, x0=None, scale=1.0):
        starts.append(x0)
        if b is None:
            raise ValueError("missing force")
        x = jnp.linalg.solve(op.to_dense(), b * scale)
        return (x, {"step": len(starts)}) if with_info else x

    def construct(state, *, step, offset):
        return DenseLinearOperator(matrix=state + (step + offset) * jnp.eye(2))

    pre = LinearPreconditioner(
        construct, solve, solver_restart=restart, solver_kwargs={"scale": 2.0}
    )
    a = jnp.array([[2.0, 0.1], [0.1, 1.0]])
    b = jnp.array([0.5, -0.4])
    x = pre(a, b, step=0, offset=0.2)
    y = pre(2 * a, b, step=2, offset=0.4)
    assert starts[0] is None
    if restart:
        assert starts[1] is None
    else:
        np.testing.assert_array_equal(starts[1], x)
    np.testing.assert_allclose((2 * a + 2.4 * jnp.eye(2)) @ y, 2 * b, atol=2e-6)
    saved = (pre.lhs, pre.x0, pre.info)
    with pytest.raises(ValueError, match="missing force"):
        pre(a, None, step=9, offset=0.3)
    assert all(v is u for v, u in zip(saved, (pre.lhs, pre.x0, pre.info), strict=True))
    assert pre.info == ({"step": 2} if with_info else None)


@pytest.mark.integration
@pytest.mark.installed_wheel
@pytest.mark.parametrize("build", [None, qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize("method", [solver.solve, solver.cg])
def test_sr_and_optax_follow_exact_two_level_energy_descent(build, method):
    h = levels(2)

    def logpsi(p, x):
        return p["b"] * x[..., 0]

    b = 0.5 * np.log(2)
    state = VariationalState(
        sampler=MetropolisLocal(h, n_chains=1),
        apply_fn=logpsi,
        parameters={"b": jnp.array(b)},
        n_samples=3,
        seed=12,
    )
    state.samples = jnp.array([[[0], [1], [1]]])
    a = np.array([[0.4, -0.7], [-0.7, 1.3]])
    op = MatrixRows(h, jnp.asarray(a), hermitian=True)

    def energy(b):
        psi = np.array([1.0, np.exp(b)])
        return psi @ a @ psi / (psi @ psi)

    step = 4

    def shift(t):
        return 0.03 + 0.01 * t

    pre = SR(qgt=build, solver=method, diag_shift=shift, mode="real")
    stats, direction = expect_and_grad(state, op, preconditioner=pre, step=step)
    epsilon = 1e-5
    gradient = (energy(b + epsilon) - energy(b - epsilon)) / (2 * epsilon)
    metric = 2 / 9 + shift(step)
    assert float(stats.mean.real) == pytest.approx(energy(b), abs=2e-6)
    assert float(direction["b"]) == pytest.approx(gradient / metric, rel=2e-5)
    opt = optax.sgd(0.02)
    _, new_params = apply_optax_update(
        opt,
        opt.init(state.parameters),
        state.parameters,
        cast_gradient_like_parameters(direction, state.parameters),
    )
    next_b = float(new_params["b"])
    assert next_b == pytest.approx(b - 0.02 * gradient / metric, abs=2e-6)
    assert energy(next_b) < energy(b)
    assert "SR(" in repr(pre)


def test_both_regularization_schedules_are_validated_and_forwarded():
    state = state_for("real")
    for option in ("diag_shift", "diag_scale"):
        sr = SR(**{option: lambda t: t})
        with pytest.raises(TypeError, match=option):
            sr.lhs_constructor(state)
    sr = SR(diag_scale=lambda t: 0.1 * t, diag_shift=lambda t: 0.2 / t)
    for step in (1, 2, 4):
        op = sr.lhs_constructor(state, step=step)
        S = covariance("real")
        ref = S + (0.2 / step) * np.eye(2) + (0.1 * step) * np.diag(S.diagonal())
        np.testing.assert_allclose(op.to_dense(), ref, atol=2e-6)
    gradient = {"test": jnp.array([0.2])}
    assert identity_preconditioner(state, gradient, step=4) is gradient


def test_new_samples_replace_the_previous_linearization():
    state = state_for("real")
    sr = SR(qgt=qgt_onthefly, solver=solver.cg, diag_shift=0.3, mode="real")
    rhs = pack([0.1, 0.4], "real")
    first = sr(state, rhs)
    labels = np.array([[0, 0, 0], [1, 1, 3]], np.int32)
    second = sr(state, rhs, samples=jnp.asarray(labels[..., None]))
    for x, rows in [(first, LABELS), (second, labels)]:
        np.testing.assert_allclose(
            covariance("real", labels=rows, shift=0.3) @ x["w"], rhs["w"], atol=5e-6
        )
    assert not np.allclose(first["w"], second["w"])
