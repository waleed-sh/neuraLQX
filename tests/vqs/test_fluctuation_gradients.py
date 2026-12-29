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


"""Compare connected-moment gradients to independent dense finite differences."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax
from neuralqx.driver import VMC
from neuralqx.nn.projectors import NonVacuum
from neuralqx.operator import QuantumFluctuation as QF
from neuralqx.utils.errors import NeuralqxValueError
from tests.driver.reference import physical_gradient
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import MatrixRows
from tests.vqs.reference import check_owned
from tests.vqs.reference import cost
from tests.vqs.reference import inverse
from tests.vqs.reference import mixed_log
from tests.vqs.reference import state_and_batch
from tests.vqs.reference import wave
from tests.vqs.test_fluctuations import dense
from tests.vqs.test_generic_rows import UserRows

pytestmark = pytest.mark.jaxjit


def check_gradient(params, gradient, objective):
    table = physical_gradient(lambda t: objective(dict(params, table=t)), params["table"])
    eps = 2.0e-5

    def evaluate(d):
        return objective(dict(params, field=params["field"] + d))

    check_owned(gradient["table"], table)
    check_owned(gradient["field"], (evaluate(eps) - evaluate(-eps)) / (2 * eps))


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "kind", ["variance", "ordered", "symmetric", "factorized", "diagonal", "inverse"]
)
def test_direct_and_sampling_derivatives_in_mixed_complex_coordinates(weighted, kind):
    state, (a, b, c), params, _ = state_and_batch(importance=weighted, chains=2, log_shift=-170.0)
    h = A + A.conj().T
    hermitian = MatrixRows(a.hilbert, jnp.asarray(h), hermitian=True)
    d = np.diag([0.75, -1.5, 2.5])
    diagonal = UserRows(a.hilbert, jnp.asarray(d), True)
    observable, value = {
        "variance": (QF(a), lambda psi: dense(psi, A)),
        "ordered": (QF(a, b), lambda psi: dense(psi, A, B)),
        "symmetric": (
            QF(hermitian, c, symmetrized=True),
            lambda psi: dense(psi, h, C, symmetric=True).real,
        ),
        "factorized": (
            QF(hermitian, c, symmetrized=True, assume_full_support=True),
            lambda psi: dense(psi, h, C, symmetric=True).real,
        ),
        "diagonal": (QF(diagonal), lambda psi: dense(psi, d)),
        "inverse": (cost(QF(a)), lambda psi: inverse(dense(psi, A))),
    }[kind]
    options = dict(chunk_size=4, operator_streaming=True, operator_streaming_chunk_size=3)
    measured = state.expect(observable, **options)
    stats, gradient = state.expect_and_grad(observable, **options)
    check_owned(stats.mean, value(wave(params)))
    check_owned(stats.variance, measured.variance)
    check_owned(stats.error_of_mean, measured.error_of_mean)
    check_gradient(params, gradient, lambda q: value(wave(q)))


@pytest.mark.parametrize("weighted", [False, True])
def test_gradient_keeps_interference_through_a_projected_out_intermediate(weighted):
    state, (a, _, _), params, _ = state_and_batch(importance=weighted, model=NonVacuum()(mixed_log))
    if not weighted:
        state.samples = jnp.array([[[1], [1], [2], [2], [2]]], dtype=jnp.int32)
    matrix = np.array([[0, 1, 2j], [0, 0, 0], [0, 0, 0]])
    op = MatrixRows(a.hilbert, jnp.asarray(matrix))

    def objective(q):
        psi = wave(q)
        psi[0] = 0
        return dense(psi, matrix)

    stats, gradient = state.expect_and_grad(QF(op))
    check_owned(stats.mean, objective(params))
    check_gradient(params, gradient, objective)


@pytest.mark.parametrize("weighted", [True, False])
def test_mixed_vmc_loss_preconditions_once_and_updates_parameters(weighted):
    state, (a, b, _), params, _ = state_and_batch(importance=weighted, chains=2)
    steps = []

    def preconditioner(vstate, grad, *, samples, step):
        assert vstate is state and samples is state.samples
        steps.append(step)
        return jax.tree.map(lambda x: x * 0.5, grad)

    def loss(q):
        psi = wave(q)
        return (np.linalg.norm(B @ psi) / np.linalg.norm(psi)) ** 2 + 0.35 * dense(psi, A)

    objective = (b.squared(), 0.35 * QF(a))
    driver = VMC(objective, optax.sgd(0.01), variational_state=state, preconditioner=preconditioner)
    observed = driver.estimate({"variance": QF(a)})
    check_owned(observed["variance"].mean, dense(wave(params), A))
    stats, updates = driver.compute_loss_and_update()
    assert steps == [0]
    check_owned(stats.mean, loss(params))
    check_gradient(params, jax.tree.map(lambda x: x * 2, updates), loss)
    driver.update_parameters(updates)
    for name in params:
        check_owned(state.parameters[name], params[name] - 0.01 * updates[name])


def test_a_covariance_only_pullback_cannot_drop_the_estimator_derivative():
    state, (a, _, _), _, _ = state_and_batch()
    with pytest.raises(NeuralqxValueError, match="Covariance"):
        state.expect_and_grad(QF(a), use_covariance=True)
    with pytest.raises(NeuralqxValueError, match="full derivative"):
        state.expect_and_forces(QF(a))


def test_adaptive_sampling_differentiates_the_joint_influence_once_for_each_batch():
    from neuralqx.sampler import ImportanceSampling
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.vqs import VariationalState
    from tests.operators.reference import levels
    from tests.vqs.adaptation import BIAS
    from tests.vqs.adaptation import CHARGE
    from tests.vqs.adaptation import FEATURE
    from tests.vqs.adaptation import model

    h = levels()
    rule = ImportanceSampling(
        exponent=1.2,
        adaptive=True,
        update_every=1,
        learning_rate=0.13,
        max_change=0.2,
        min_ess_fraction=0.01,
        probes=1,
    )
    state = VariationalState(
        MetropolisLocal(h, n_chains=4, importance_sampling=rule),
        apply_fn=model,
        parameters={"table": jnp.array([[0.36]])},
        seed=212,
        n_samples=128,
    )
    op = QF(UserRows(h, jnp.diag(jnp.asarray(CHARGE)), True))
    labels = np.asarray(state.samples)[..., 0]
    measure = state.sample_measure
    logpsi = BIAS + 0.36 * FEATURE
    frequencies = np.bincount(labels.ravel(), minlength=3) / labels.size

    def refit(probabilities):
        weights = probabilities * np.exp((2 - rule.exponent) * logpsi)
        weights /= weights.sum()
        centered = (CHARGE - weights @ CHARGE) ** 2
        value = weights @ centered
        derivative = 2 * (weights * (centered - value)) @ FEATURE
        return value, derivative

    # A single real parameter makes the squared random-sign projection exact.
    epsilon = 2e-5
    influence = []
    for delta in epsilon * (np.eye(3) - frequencies):
        influence.append(
            (refit(frequencies + delta)[1] - refit(frequencies - delta)[1]) / (2 * epsilon)
        )
    variance = np.square(influence)
    slope = (frequencies * (logpsi - frequencies @ logpsi)) @ variance
    step = rule.learning_rate * slope / (frequencies @ variance)
    expected = rule.exponent + np.clip(step, -rule.max_change, rule.max_change)
    value, derivative = refit(frequencies)
    for _ in range(2):
        stats, grad = state.expect_and_grad(op)
        check_owned(stats.mean, value)
        check_owned(grad["table"], [[derivative]])
        check_owned(state.sampling_exponent, expected)
        assert state.sample_measure is measure


@pytest.mark.parametrize("weighted", [False, True])
def test_energy_and_variance_share_action_rows_and_match_independent_terms(weighted):
    from neuralqx.vqs.estimators.fluctuations import prepare_fluctuation
    from neuralqx.vqs.estimators.options import LocalEstimatorOptions

    state, (_, _, c), params, _ = state_and_batch(importance=weighted, chains=2)
    variance = QF(c)
    loss = (c, 0.35 * variance)
    flat = state.samples.reshape(-1, 1)
    plan = prepare_fluctuation(state, loss, flat, LocalEstimatorOptions())
    assert len(plan.connections) == 2

    def objective(q):
        psi = wave(q)
        mean = np.vdot(psi, C @ psi).real / np.vdot(psi, psi).real
        return mean + 0.35 * dense(psi, C)

    independent = (c.replace(matrix=c.matrix.copy()), 0.35 * variance)
    separate, gradient = state.expect_and_grad(independent)
    for terms in (loss, loss[::-1]):
        stats, grad = state.expect_and_grad(terms)
        measured = state.expect(terms)
        for key in ("mean", "variance", "error_of_mean"):
            check_owned(getattr(stats, key), getattr(separate, key))
            check_owned(getattr(measured, key), getattr(separate, key))
        check_owned(stats.mean, objective(params))
        check_gradient(params, grad, objective)
        for name in params:
            check_owned(grad[name], gradient[name])


@pytest.mark.parametrize("weighted", [False, True])
def test_work_sharing_does_not_change_finite_sample_objectives_or_gradients(weighted):
    state, (a, _, c), _, _ = state_and_batch(importance=weighted)
    batch = jnp.array([[[1], [1], [2]]])
    if weighted:
        state.set_samples(batch, log_density=jnp.zeros((1, 3)))
    else:
        state.samples = batch
    for op in (c, a):
        penalty = 0.25 * QF(op)
        same, grad = state.expect_and_grad((op, penalty))
        independent, reference = state.expect_and_grad(
            (op.replace(matrix=op.matrix.copy()), penalty)
        )
        for key in ("mean", "variance", "error_of_mean"):
            check_owned(getattr(same, key), getattr(independent, key))
        for name in grad:
            check_owned(grad[name], reference[name])
