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


"""Verify global fluctuation statistics, gradients and device residency."""

import numpy as np
import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.operator import QuantumFluctuation as QF
from neuralqx.vqs.estimators.fluctuations import prepare_fluctuation
from neuralqx.vqs.estimators.options import LocalEstimatorOptions
from neuralqx.vqs.expectation.fluctuations import _pullback
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.sharding.layouts import execution
from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE
from tests.vqs.reference import PROPOSAL_COUNTS
from tests.vqs.reference import check_owned
from tests.vqs.reference import state_and_batch
from tests.vqs.reference import wave
from tests.vqs.test_fluctuation_gradients import check_gradient
from tests.vqs.test_fluctuations import dense

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def check_fluctuations(weighted, width, *, guard=False):
    """The basis populations differ across workers, including the two ranks."""
    state, (a, b, c), params, labels = state_and_batch(
        importance=weighted, chains=jax.device_count(), width=width, log_shift=16.0
    )
    psi = wave(params)
    w = abs(psi[labels]) ** 2 / PROPOSAL_COUNTS[labels] if weighted else np.ones(labels.shape)
    w /= w.mean()
    ra, rb, rab = [((matrix @ psi) / psi)[labels] for matrix in (A, B, A @ B)]
    ma, mb, mab = [np.mean(rows * w) for rows in (ra, rb, rab)]
    delta = w * (rab - mab - mb * (ra - ma) - ma * (rb - mb))
    opts = dict(chunk_size=5, operator_streaming=True, operator_streaming_chunk_size=2)
    op = QF(a, b)
    estimates = state.local_estimators(op, **opts)
    stats, gradient = state.expect_and_grad(op, **opts)
    check_owned(stats.mean, dense(psi, A, B))
    check_owned(stats.variance, np.var(delta))
    check_owned(stats.error_of_mean, np.sqrt(np.var(delta.mean(axis=1)) / len(labels)))
    check_owned(estimates.to_stats().mean, stats.mean)
    if len(labels) >= 2:
        refits = []
        for k in range(len(labels)):
            keep = np.arange(len(labels)) != k
            x, y, z = [np.average(r[keep], weights=w[keep]) for r in (ra, rb, rab)]
            refits.append(z - x * y)
        corrected = state.expect(op, jackknife=True, **opts)
        full = mab - ma * mb
        check_owned(corrected.mean, full - (len(labels) - 1) * (np.mean(refits) - full))
        check_owned(corrected.error_of_mean, np.sqrt((len(labels) - 1) * np.var(refits)))
    check_gradient(params, gradient, lambda q: dense(wave(q), A, B))
    if weighted:
        check_owned(estimates.weights, w / labels.size)
    if width > 1:
        assert gradient["table"].sharding == state.parameters["table"].sharding
        assert not gradient["table"].sharding.is_fully_replicated
    variance = QF(a)
    results = jax.block_until_ready(state.expect_and_grad(variance, **opts))
    check_owned(results[0].mean, dense(psi, A))
    check_gradient(params, results[1], lambda q: dense(wave(q), A))
    mixed = (c, 0.25 * QF(c))

    def loss(q):
        psi = wave(q)
        return np.vdot(psi, C @ psi).real / np.vdot(psi, psi).real + 0.25 * dense(psi, C)

    measured = state.expect(mixed, **opts)
    joint, derivative = state.expect_and_grad(mixed, **opts)
    check_owned(joint.mean, loss(params))
    check_owned(joint.variance, measured.variance)
    check_gradient(params, derivative, loss)
    if guard:
        with jax.transfer_guard("disallow"):
            jax.block_until_ready(state.expect_and_grad(variance, **opts))
            jax.block_until_ready(state.expect_and_grad(mixed, **opts))


@pytest.mark.parametrize("weighted", [False, True])
def test_all_three_axes_joint_moments_and_gradients(weighted):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor axes")
    with execution(
        operators=True, tensor=2, mesh_sample_axis_size=n // 4, mesh_operator_axis_size=2
    ):
        assert tensor_mesh().devices.shape == (n // 4, 2, 2)
        check_fluctuations(weighted, 2, guard=True)


@pytest.mark.parametrize("weighted", [False, True])
def test_sample_workers_reduce_moments_without_gathering_rows(weighted):
    with execution():
        check_fluctuations(weighted, 1, guard=True)
        state, (a, b, _), _, _ = state_and_batch(importance=weighted, chains=jax.device_count())
        flat = state.samples.reshape(-1, 1)
        options = LocalEstimatorOptions(chunk_size=5)
        plan = prepare_fluctuation(state, QF(a, b), flat, options, with_score=not weighted)
        measure = state.sampling_measure_for(state.samples)
        compiled = _pullback.lower(
            state.apply_variables_kernel,
            state.merge_variables_kernel,
            state.parameters,
            state.model_state,
            flat,
            plan.connections,
            measure.log_density.reshape(-1) if weighted else None,
            moment=plan.moment,
            layout=plan.layout,
            sample_shape=state.samples.shape[:-1],
            chunk_size=5,
        ).compile()
        calls = _COLLECTIVE.findall(compiled.as_text())
        assert calls and set(calls) == {"all-reduce"}, calls


def test_all_three_axes_tensor_mlp_and_vertex_sum_agree_with_dense_direction():
    import jax.numpy as jnp

    from neuralqx.jax.sharding import place_sample_batch
    from neuralqx.sampler import ImportanceSampling
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.vqs import VariationalState
    from tests.nn.physics import spin_hamiltonian
    from tests.nn.reference import basis
    from tests.nn.reference import directions
    from tests.nn.reference import evaluate
    from tests.nn.reference import make_model
    from tests.nn.reference import parameters
    from tests.nn.reference import shifted
    from tests.samplers.reference import levels
    from tests.sharding.nn.expectations import directional_derivative

    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires independent sample, operator and tensor axes")
    with execution(
        operators=True, tensor=2, mesh_sample_axis_size=n // 4, mesh_operator_axis_size=2
    ):
        model = make_model("mlp")
        params = parameters(model)
        h = levels(2, 4)
        op, matrix = spin_hamiltonian(h)
        rows = basis(4)
        state = VariationalState(
            MetropolisLocal(
                h, n_chains=n, importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False)
            ),
            model,
            n_samples=len(rows) * n,
            seed=13,
        )
        samples = place_sample_batch(jnp.asarray(np.tile(rows, (n, 1, 1))))
        state.set_samples(samples, log_density=jnp.zeros_like(samples[..., 0], dtype=jnp.float32))
        assert any(not p.sharding.is_fully_replicated for p in jax.tree.leaves(state.parameters))

        def reference(p):
            return dense(np.exp(evaluate("mlp", p, rows)), matrix)

        direction = directions(params)
        finite = (
            reference(shifted(params, direction, 2e-4))
            - reference(shifted(params, direction, -2e-4))
        ) / 4e-4
        for fast in (False, True):
            observable = QF(op, assume_full_support=fast)
            stats, grad = state.expect_and_grad(observable, chunk_size=11)
            np.testing.assert_allclose(stats.mean, reference(params), atol=1e-5, rtol=2e-5)
            np.testing.assert_allclose(
                directional_derivative(grad, direction, False), finite, atol=3e-5, rtol=3e-4
            )
