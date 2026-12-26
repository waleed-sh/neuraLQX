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


"""Tempered probabilities, ratio estimators, effective sample size, and frozen batches."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import OperatorBlur
from neuralqx.sampler.importance import WeightedLocalEstimators
from neuralqx.sampler.importance.measure import TemperedApply
from neuralqx.sampler.importance.measure import normalized_weights
from neuralqx.vqs import VariationalState
from neuralqx.vqs import expect_and_grad
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from ..reference import log_table_values


@pytest.mark.parametrize(
    "controls",
    [
        {"exponent": np.inf},
        {"min_exponent": 0},
        {"exponent": 2.1},
        {"max_exponent": 0.1},
        {"learning_rate": 0},
        {"max_change": -1},
        {"min_ess_fraction": 0},
        {"min_ess_fraction": 1.1},
        {"update_every": 0},
        {"update_every": True},
        {"probes": 2.5},
        {"adaptive": 1},
    ],
)
def test_importance_controls_reject_undefined_measures(controls):
    with pytest.raises((TypeError, ValueError)):
        ImportanceSampling(**controls)


@pytest.mark.parametrize(
    "controls",
    [
        {"probability": 0},
        {"probability": 1},
        {"probability": np.nan},
        {"chunk_size": 0},
        {"chunk_size": True},
    ],
)
def test_blur_controls_reject_undefined_transport(controls):
    with pytest.raises(ValueError):
        OperatorBlur(object(), **controls)


@pytest.mark.parametrize("offset", [-800, 0, 800])
@pytest.mark.parametrize("exponent", [0.5, 1.4, 2.0])
def test_normalized_born_weights_are_scale_invariant_and_frozen(offset, exponent):
    logs = jnp.array([-0.7 + 0.8j, 0.5 - 0.4j, 0.9 + 0.2j])
    density = exponent * jnp.real(logs) + offset
    expected = np.exp((2 - exponent) * np.asarray(logs).real)
    expected /= expected.sum()
    weights = normalized_weights(logs, density)
    np.testing.assert_allclose(weights, expected, rtol=8e-5)
    np.testing.assert_array_equal(
        jax.jacrev(lambda t: normalized_weights(logs * t, density))(1.0), 0
    )


@pytest.mark.parametrize("scale", [0.07, 1.0, 32.0])
def test_ratio_estimates_and_effective_size(scale):
    weights = scale * np.array([[1.0, 2.0, 5.0, 4.0], [1, 2, 5, 4]])
    values = np.array([[1 + 2j, -2j, 0.5, 2], [-1.0, 5, 2j, 0.1]])
    est = WeightedLocalEstimators(jnp.asarray(weights * values), jnp.asarray(weights))
    mean = np.sum(weights * values) / weights.sum()
    assert complex(est.mean) == pytest.approx(mean, abs=2e-6)
    assert complex(est.to_stats().mean) == pytest.approx(mean, abs=2e-6)
    assert float(est.ess) == pytest.approx(
        weights.sum() ** 2 / np.sum(weights**2), rel=2e-6
    )
    np.testing.assert_allclose(est.weights, weights / weights.sum(), rtol=1e-6)
    np.testing.assert_allclose(est.data, values * weights / weights.mean(), rtol=1e-6)


def log_table(params, x):
    return params["log"][x[..., 0]]


@pytest.mark.parametrize("adaptive", [False, True])
def test_measured_serial_batch_reweights_born_energy_gradient_and_metric(adaptive):
    h = levels(3)
    config = ImportanceSampling(
        exponent=1.0, adaptive=adaptive, update_every=1, probes=1
    )
    sampler = MetropolisLocal(h, n_chains=1, importance_sampling=config)
    amplitudes = np.array([1.0, 2.0, 3.0])
    logs = np.log(amplitudes)
    state = VariationalState(
        sampler=sampler,
        apply_fn=log_table,
        parameters={"log": jnp.asarray(logs)},
        n_samples=6,
        seed=5,
    )
    labels = np.repeat(np.arange(3, dtype=np.int32), amplitudes.astype(int))
    x = jnp.asarray(labels.reshape(1, -1, 1))
    state.set_samples(x, log_density=jnp.asarray(logs[labels][None, :]))
    observable = np.array([-2.0, 0.5, 1.7])
    hamiltonian = MatrixRows(h, jnp.diag(jnp.asarray(observable)), hermitian=True)
    stats, gradient = expect_and_grad(state, hamiltonian)
    born = amplitudes**2 / np.sum(amplitudes**2)
    energy = born @ observable
    assert float(np.real(stats.mean)) == pytest.approx(energy, abs=2e-6)
    np.testing.assert_allclose(
        gradient["log"], 2 * born * (observable - energy), atol=3e-6
    )
    expected = np.diag(born) - np.outer(born, born)
    for method in (qgt_jacobian_dense, qgt_onthefly):
        np.testing.assert_allclose(
            method(state, mode="real").to_dense(), expected, atol=2e-6
        )
    np.testing.assert_allclose(
        state.sample_weights,
        amplitudes[labels][None, :] / sum(amplitudes[labels]),
        atol=2e-6,
    )
    assert float(state.sampling_ess) == pytest.approx(
        1 / np.sum(np.asarray(state.sample_weights) ** 2), rel=2e-6
    )
    assert float(state.sampling_exponent) == 1.0
    with pytest.raises(ValueError, match="sampling density"):
        state.sampling_measure_for(x + 0)


def test_live_adaptation_updates_only_future_batches_and_respects_bounds():
    h = levels(3)
    config = ImportanceSampling(
        exponent=0.8,
        min_exponent=0.75,
        max_exponent=1.5,
        max_change=0.04,
        min_ess_fraction=1.0,
        update_every=1,
        probes=1,
    )
    sampler = MetropolisLocal(h, n_chains=16, importance_sampling=config)
    state = VariationalState(
        sampler=sampler,
        apply_fn=log_table,
        parameters={"log": jnp.array([-0.8, 0.1, 0.5])},
        n_samples=256,
        seed=42,
    )
    obs = MatrixRows(h, jnp.diag(jnp.array([0.2, 1.5, -0.4])), hermitian=True)
    samples, _ = state.sample()
    measure = state.sample_measure
    initial = float(measure.exponent)
    values = np.asarray(state.log_value(samples)).real
    np.testing.assert_allclose(measure.log_density, initial * values, atol=2e-6)
    np.testing.assert_allclose(
        measure.exponent_score, values - values.mean(), atol=2e-6
    )
    expect_and_grad(state, obs)
    next_exponent = float(state.sampling_exponent)
    assert initial < next_exponent <= initial + config.max_change + 2e-6
    expect_and_grad(state, obs)
    assert (
        float(state.sampling_exponent) == next_exponent
        and state.sample_measure is measure
    )
    state.sample()
    assert float(state.sample_measure.exponent) == next_exponent
    assert state.sample_measure.batch_id == measure.batch_id + 1


@pytest.mark.parametrize("value", [False, True])
def test_sampling_options_and_tempered_projector_metadata(value):
    sampler = MetropolisLocal(levels(), importance_sampling=value, operator_blur=False)
    assert isinstance(sampler.importance_sampling, ImportanceSampling) == value
    model = TemperedApply(log_table_values)
    assert model.has_projector

    def ordinary(p, x):
        return log_table_values(p, x)

    ordinary.has_projector = False
    toned = TemperedApply(ordinary)
    assert not toned.has_projector
    logs = jnp.asarray([0.7j, -0.4])
    x = jnp.array([[1], [0]])
    np.testing.assert_allclose(
        toned((logs, 1.2), x), 0.6 * np.asarray(logs)[[1, 0]], atol=1e-6
    )
