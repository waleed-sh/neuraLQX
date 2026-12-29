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


"""Independent finite Hilbert space checks of connected quantum measurements."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.nn.projectors import NonVacuum
from neuralqx.operator import QuantumFluctuation as QF
from neuralqx.operator import SumOfSquares
from neuralqx.utils.errors import NeuralqxNotImplementedError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.stats import statistics
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import MatrixRows
from tests.vqs.reference import PROPOSAL_COUNTS
from tests.vqs.reference import check_owned
from tests.vqs.reference import mixed_log
from tests.vqs.reference import state_and_batch
from tests.vqs.reference import wave
from tests.vqs.test_generic_rows import UserRows

pytestmark = pytest.mark.jaxjit


def dense(psi, a, b=None, *, symmetric=False):
    """Contract full matrices, including intermediate states absent from the sample."""
    psi = psi / np.linalg.norm(psi)
    mean_a = np.vdot(psi, a @ psi)
    if b is None:
        residual = a @ psi - mean_a * psi
        return np.vdot(residual, residual).real
    product = (a @ b + b @ a) / 2 if symmetric else a @ b
    return np.vdot(psi, product @ psi) - mean_a * np.vdot(psi, b @ psi)


@pytest.mark.parametrize("weighted", [False, True])
def test_ordering_and_nonnormal_actions_on_the_same_cached_samples(weighted):
    state, (a, b, c), params, _ = state_and_batch(importance=weighted, chains=2, log_shift=170.0)
    psi = wave(params)
    batch = state.samples
    for op, reference in (
        (QF(a), dense(psi, A)),
        (QF(a, assume_full_support=True), dense(psi, A)),
        (QF(a.adjoint), dense(psi, A.conj().T)),
        (QF(a, a), dense(psi, A, A)),
        (QF(a, b), dense(psi, A, B)),
        (QF(b, a), dense(psi, B, A)),
        (QF(a, b).adjoint, dense(psi, A, B).conjugate()),
        (QF(a, b, symmetrized=True), dense(psi, A, B, symmetric=True)),
        (QF(c, c), dense(psi, C)),
        (QF(a + 0.75j * b), dense(psi, A + 0.75j * B)),
        (QF(a.squared()), dense(psi, A.conj().T @ A)),
        (QF(SumOfSquares((a, b))), dense(psi, A.conj().T @ A + B.conj().T @ B)),
    ):
        result = state.expect(op, chunk_size=5)
        check_owned(result.mean, reference, atol=1e-8 if jax.config.x64_enabled else 2e-4)
        assert state.samples is batch


@pytest.mark.parametrize("weighted", [False, True])
def test_joint_influence_retains_covariances_weights_and_chain_order(weighted):
    state, (a, b, _), params, labels = state_and_batch(
        importance=weighted, chains=4, log_shift=-170.0
    )
    psi = wave(params)
    weights = (
        (abs(psi[labels]) ** 2 / PROPOSAL_COUNTS[labels]) if weighted else np.ones(labels.shape)
    )
    weights /= weights.mean()
    ra, rb, rab = [((matrix @ psi) / psi)[labels] for matrix in (A, B, A @ B)]
    ma, mb, mab = [np.mean(rows * weights) for rows in (ra, rb, rab)]
    delta = weights * (rab - mab - mb * (ra - ma) - ma * (rb - mb))
    estimates = state.local_estimators(QF(a, b))
    summary = estimates.to_stats()
    check_owned(summary.mean, mab - ma * mb)
    check_owned(summary.variance, np.mean(abs(delta) ** 2))
    check_owned(summary.error_of_mean, np.sqrt(np.var(delta.mean(axis=1)) / len(labels)))
    assert int(summary.n_samples) == labels.size
    if weighted:
        check_owned(state.sample_weights, weights / labels.size)
    for kwargs in (
        dict(method="fft", max_lag=4),
        dict(method="blocking", block_size=2),
        dict(method="iid"),
    ):
        actual = estimates.to_stats(**kwargs)
        expected = statistics(delta, **kwargs)
        for key in ("error_of_mean", "r_hat", "tau_int"):
            check_owned(getattr(actual, key), getattr(expected, key))


@pytest.mark.parametrize("weighted", [False, True])
def test_a_path_through_a_wavefunction_node_survives(weighted):
    state, (a, _, _), _, _ = state_and_batch(importance=weighted, model=NonVacuum()(mixed_log))
    # X|1> = |0>, but psi(0) = 0. Multiplying local estimates loses the entire product.
    x = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 0]])
    y = np.array([[0, -1j, 0], [1j, 0, 0], [0, 0, 0]])
    X, Y = (MatrixRows(a.hilbert, jnp.asarray(m), hermitian=True) for m in (x, y))
    if weighted:
        labels = jnp.array([[[0], [1], [0], [1]]])
        state.set_samples(labels, log_density=jnp.zeros((1, 4)))
    else:
        state.samples = jnp.ones((1, 4, 1), dtype=jnp.int32)
    check_owned(state.expect(QF(X)).mean, 1)
    check_owned(state.expect(QF(X, Y)).mean, -1j)
    check_owned(state.expect(QF(Y, X)).mean, 1j)
    check_owned(state.expect(QF(X, Y, symmetrized=True)).mean, 0)
    with pytest.raises(NeuralqxValueError, match="Projected"):
        state.expect(QF(X, assume_full_support=True))


def test_diagonal_centring_preserves_small_variations_on_a_large_background():
    state, (a, _, _), _, _ = state_and_batch()
    vals = np.array([-1.0, 2.0, -1.0])
    op = UserRows(a.hilbert, jnp.diag(jnp.asarray(vals + 2**18)), True)
    check_owned(state.expect(QF(op)).mean, 2)
    check_owned(state.expect(QF(op, op)).mean, 2)
    check_owned(state.expect(QF(UserRows(a.hilbert, jnp.eye(3), True))).mean, 0)


def test_generic_row_protocol_and_outer_transforms():
    state, (a, b, _), params, _ = state_and_batch()
    generic = UserRows(a.hilbert, a.matrix)
    psi = wave(params)
    check_owned(state.expect(QF(generic, b)).mean, dense(psi, A, B))
    batches = jnp.asarray([[[0], [2], [1]], [[2], [2], [1]]])

    def evaluate(x):
        return state.expect(QF(a, b), samples=x, chunk_size=2).mean

    actual = jax.jit(jax.vmap(evaluate))(batches)
    means = [np.mean(((m @ psi) / psi)[np.asarray(batches)[..., 0]], axis=1) for m in (A, B, A @ B)]
    check_owned(actual, means[2] - means[0] * means[1])


def test_reject_uncorrected_tempering_and_averaging_nonlinear_batch_estimates():
    state, (a, _, _), _, _ = state_and_batch(power=1.5)
    with pytest.raises(NeuralqxValueError, match="Born"):
        state.expect(QF(a))
    with pytest.raises(NeuralqxNotImplementedError, match="ordinary sample-wise"):
        state.expect_to_precision(QF(a), atol=0.1)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("pair", [False, True])
def test_delete_chain_jackknife_matches_independent_refits(weighted, pair):
    state, (a, b, _), params, labels = state_and_batch(importance=weighted, chains=4)
    psi = wave(params)
    w = abs(psi[labels]) ** 2 / PROPOSAL_COUNTS[labels] if weighted else np.ones(labels.shape)
    op = QF(a, b) if pair else QF(a)

    def estimate(mask):
        def avg(m):
            return np.average(((m @ psi) / psi)[labels[mask]], weights=w[mask])

        if pair:
            return avg(A @ B) - avg(A) * avg(B)
        return avg(A.conj().T @ A).real - abs(avg(A)) ** 2

    chains = np.arange(len(labels))
    full = estimate(chains)
    refits = np.array([estimate(chains != k) for k in chains])
    expected = full - (len(chains) - 1) * (refits.mean() - full)
    error = np.sqrt((len(chains) - 1) * np.var(refits))
    result = state.expect(op, jackknife=True)
    check_owned(result.mean, expected)
    check_owned(result.error_of_mean, error)
    check_owned(result.variance, state.expect(op).variance)


def test_independent_chain_correction_removes_the_variance_bias_for_binary_draws():
    # Exhaust every ordered pair of independent draws at p(0) = p(1) = 1/2.
    state, (a, _, _), _, _ = state_and_batch(chains=2)
    op = QF(UserRows(a.hilbert, jnp.diag(jnp.array([0.0, 1.0, 0.0])), True))
    samples = jnp.array([[[[i]], [[j]]] for i in range(2) for j in range(2)])

    def estimate(x):
        return (state.expect(op, samples=x).mean, state.expect(op, samples=x, jackknife=True).mean)

    plug_in, corrected = jax.jit(jax.vmap(estimate))(samples)
    check_owned(plug_in.mean(), 0.125)
    check_owned(corrected.mean(), 0.25)
    with pytest.raises(NeuralqxValueError, match="two independent chains"):
        state.expect(op, samples=samples[0, :1], jackknife=True)


def test_undefined_leave_one_out_normalization_reports_undefined_error():
    state, (a, _, _), _, _ = state_and_batch(
        importance=True, chains=2, model=NonVacuum()(mixed_log)
    )
    state.set_samples(jnp.array([[[0], [0]], [[1], [2]]]), log_density=jnp.zeros((2, 2)))
    assert np.isfinite(state.expect(QF(a)).mean)
    summary = state.expect(QF(a), jackknife=True)
    assert np.isnan(summary.mean) and np.isnan(summary.error_of_mean)


def test_ordered_pair_has_the_same_finite_batch_semantics_after_pytree_reconstruction():
    state, (_, _, c), params, _ = state_and_batch()
    labels = np.array([1, 1, 2])
    batch = jnp.asarray(labels.reshape(1, -1, 1))
    psi = wave(params)
    x = ((C @ psi) / psi)[labels].real.mean()
    ordered = ((C @ C @ psi) / psi)[labels].mean() - x**2
    assert abs(ordered.imag) > 0.01

    def measure(op):
        return state.expect(op, samples=batch).mean

    compiled = jax.jit(measure)
    for op, expected in (
        (QF(c, c), ordered),
        (QF(c, c, symmetrized=True), ordered.real),
        (QF(c), ordered.real),
    ):
        check_owned(measure(op), expected)
        check_owned(compiled(op), expected)
    # First use under a closed-over jit must not leave a tracer in the wrapper.
    captured = QF(c)
    with jax.checking_leaks():
        check_owned(jax.jit(lambda x: state.expect(captured, samples=x).mean)(batch), ordered.real)
    check_owned(measure(captured), ordered.real)
