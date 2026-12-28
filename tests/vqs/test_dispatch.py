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


"""User estimator extensions and the admissible differentiation routes."""

from typing import Any

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import PenaltyCost
from neuralqx.operator import symbolic as s
from neuralqx.sampler import MetropolisLocal
from neuralqx.utils.errors import NeuralqxNotImplementedError
from neuralqx.vqs import LocalEstimatorOptions
from neuralqx.vqs import LocalEstimators
from neuralqx.vqs import VariationalState
from neuralqx.vqs import register_local_estimator
from neuralqx.vqs import register_penalty_expect
from neuralqx.vqs import register_penalty_expect_and_forces
from neuralqx.vqs import register_penalty_expect_and_grad
from neuralqx.vqs.estimators.statistics import tree_l2_norm
from neuralqx.vqs.expectation.forces import forces_from_local_values
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from .reference import FEATURES
from .reference import cost
from .reference import reference
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


class Charge:
    is_diagonal = True
    is_hermitian = True


class NoAdjoint(MatrixRows):
    @property
    def adjoint(self):
        raise NotImplementedError


class ConstantOffset(PenaltyCost):
    """Shift the parent energy by one without changing any derivative."""

    def expectation_value(self, parent_expectation):
        return 1 + parent_expectation

    def expectation_gradient(self, parent_expectation):
        return 1.0


@pytest.mark.installed_wheel
def test_compiled_occupation_uses_discrete_estimators_and_covariance():
    space = levels(2)
    occupation = (
        s.SymbolicOperatorBuilder(space, "occupation", hermitian=True)
        .for_each("i", over=(0,))
        .emit(matrix_element=s.site("i").value)
        .compile()
    )
    state = VariationalState(
        MetropolisLocal(space, n_chains=2),
        apply_fn=lambda p, x: x[..., 0] * p["weight"],
        parameters={"weight": jnp.array(0.0)},
        n_samples=4,
        seed=7,
    )
    # For log psi(n) = w*n at w=0 the two occupations are equiprobable.
    # The force is Var(n) and the real derivative is twice that variance.
    state.samples = jnp.array([[[0], [1]], [[0], [1]]], dtype=jnp.int32)
    stats, gradient = state.expect_and_grad(occupation)
    np.testing.assert_allclose(stats.mean, 0.5)
    np.testing.assert_allclose(gradient["weight"], 0.5)
    _, force = state.expect_and_forces(occupation)
    np.testing.assert_allclose(force["weight"], 0.25)
    for op in (occupation, occupation.squared()):
        np.testing.assert_array_equal(
            state.local_estimators(op).data, state.samples[..., 0]
        )


@pytest.mark.parametrize("as_decorator", [True, False])
def test_extensible_diagonal_observable_with_complex_forces_and_tempered_scores(
    as_decorator,
):
    class LocalCharge(Charge):
        pass

    def local(
        state: VariationalState,
        op: LocalCharge,
        samples: Any,
        options: LocalEstimatorOptions,
    ):
        return LocalEstimators(samples[..., 0].astype(jnp.result_type(float)) ** 2)

    if as_decorator:
        register_local_estimator(precedence=2)(local)
    else:
        register_local_estimator(local, precedence=2)
    v, _, p, labels = state_and_batch(power=1.25, chains=2)
    op = LocalCharge()
    q = np.arange(3) ** 2
    prob = abs(wave(p)) ** 1.25
    prob /= prob.sum()
    mean = q @ prob
    np.testing.assert_array_equal(v.local_estimators(op).data, q[labels])
    stats, forces = v.expect_and_forces(op, samples=v.samples)
    centered = prob * (q - mean)
    np.testing.assert_allclose(stats.mean, mean, atol=2e-6)
    np.testing.assert_allclose(forces["field"], np.vdot(FEATURES, centered), atol=1e-6)
    _, g = v.expect_and_grad(op)
    np.testing.assert_allclose(
        g["field"], 1.25 * np.real(np.vdot(FEATURES, centered)), atol=2e-6
    )
    np.testing.assert_allclose(g["table"][:, 0], 1.25**2 * centered, atol=2e-6)
    with pytest.raises(NotImplementedError, match="Non-covariance"):
        v.expect_and_grad(op, use_covariance=False)


@pytest.mark.parametrize("as_decorator", [True, False])
def test_specialized_penalty_rules_dispatch_through_public_state_methods(as_decorator):
    class Offset(ConstantOffset):
        pass

    entries = []

    def expect(state: VariationalState, op: Offset, kwargs: dict):
        entries.append("expect")
        stats = state.expect(op.parent, **kwargs)
        return stats.replace(mean=stats.mean + 1)

    def forces(state: VariationalState, op: Offset, kwargs: dict):
        entries.append("forces")
        stats, force = state.expect_and_forces(op.parent, **kwargs)
        return stats.replace(mean=stats.mean + 1), force

    def grad(state: VariationalState, op: Offset, kwargs: dict, use_covariance: Any):
        entries.append("gradient")
        stats, g = state.expect_and_grad(
            op.parent, use_covariance=use_covariance, **kwargs
        )
        return stats.replace(mean=stats.mean + 1), g

    for register, rule in (
        (register_penalty_expect, expect),
        (register_penalty_expect_and_forces, forces),
        (register_penalty_expect_and_grad, grad),
    ):
        if as_decorator:
            register(precedence=2)(rule)
        else:
            register(rule, precedence=2)
    v, (_, _, c), p, _ = state_and_batch(chains=2)
    op = Offset(c)
    local, mean = reference("hermitian", p, power=2)
    centered = abs(wave(p)) ** 2 * (local - mean) / sum(abs(wave(p)) ** 2)
    for result in (v.expect(op), v.expect_and_forces(op)[0], v.expect_and_grad(op)[0]):
        np.testing.assert_allclose(result.mean, mean + 1, atol=2e-6)
    assert entries == ["expect", "forces", "gradient"]
    np.testing.assert_allclose(
        v.expect_and_forces(op)[1]["field"], np.vdot(FEATURES, centered), atol=1e-6
    )


@pytest.mark.parametrize("kind", ["nonhermitian", "adjoint-sequence"])
def test_forward_only_operator_has_the_same_full_derivative_without_an_adjoint(kind):
    from .reference import check_estimate

    case = state_and_batch(chains=2)
    v, (a, b, c), p, labels = case
    a = NoAdjoint(a.hilbert, a.matrix)
    check_estimate((v, (a, b, c), p, labels), kind, importance=False, covariance=False)


@pytest.mark.parametrize("importance", [False, True])
def test_covariance_rejects_estimators_that_require_direct_parameter_derivatives(
    importance,
):
    v, (a, b, c), _, _ = state_and_batch(importance=importance)
    for op in (a, a.squared(), (c, b), (c, a.squared()), cost(a.squared())):
        with pytest.raises(ValueError):
            v.expect_and_forces(op)
        with pytest.raises(ValueError):
            v.expect_and_grad(op, use_covariance=True)
    with pytest.raises(ValueError, match="Hilbert"):
        v.expect(MatrixRows(levels(2), jnp.eye(2), hermitian=True))
    with pytest.raises(ValueError, match="sequence"):
        v.expect(())
    error = TypeError if importance else NeuralqxNotImplementedError
    with pytest.raises(error):
        v.local_estimators(object())


def test_preconditioner_receives_the_measured_gradient_step_and_sample_identity():
    v, (_, _, c), p, _ = state_and_batch(chains=2)
    samples = v.samples

    def divide(state, gradient, *, step, samples):
        assert state is v and samples is v.samples
        return jax.tree.map(lambda t: t / (step + 1), gradient)

    stats, g = v.expect_and_grad(c, preconditioner=divide, step=3, samples=samples)
    raw, force = v.expect_and_forces(c, samples=samples)
    np.testing.assert_allclose(stats.mean, raw.mean)
    np.testing.assert_allclose(g["table"], force["table"] / 2, atol=2e-6)
    np.testing.assert_allclose(g["field"], force["field"].real / 2, atol=2e-6)
    local, _ = reference("hermitian", p, power=2)
    direct = forces_from_local_values(v, samples, jnp.asarray(local)[samples[..., 0]])
    for k in direct:
        np.testing.assert_allclose(direct[k], force[k], atol=2e-6)
    np.testing.assert_allclose(
        tree_l2_norm(g), np.sqrt(sum(np.vdot(x, x).real for x in g.values())), atol=2e-6
    )
    assert tree_l2_norm({}) == 0


def test_bad_options_are_rejected_consistently_by_all_estimator_entry_points():
    v, (a, _, c), _, _ = state_and_batch()
    for opts in (
        {"chunk_size": 0},
        {"operator_streaming_chunk_size": -2},
        {"operator_chunk_size": 1, "operator_streaming_chunk_size": 2},
        {"options": LocalEstimatorOptions(chunk_size=2), "chunk_size": 1},
    ):
        for method in (
            v.local_estimators,
            v.expect,
            v.expect_and_grad,
            v.expect_and_forces,
        ):
            with pytest.raises(ValueError):
                method(c, **opts)
    for method, op in ((v.expect_and_grad, a), (v.expect_and_forces, c)):
        with pytest.raises(TypeError, match="extraneous"):
            method(op, extraneous=1)
    with pytest.raises(ValueError):
        v.expect(c, samples=jnp.zeros((2, 3, 7)))
    with pytest.raises(ValueError, match=r"sampling|covariance|Covariance"):
        state_and_batch(power=1.5)[0].expect_and_grad(cost(c), use_covariance=True)
