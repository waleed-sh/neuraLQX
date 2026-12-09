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


"""State construction, exact enumeration, sample ownership and checkpoint continuation."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from neuralqx.vqs.core.evaluation import amplitudes_from_log_values
from neuralqx.vqs.core.evaluation import restore_log_values
from tests.operators.reference import levels

from .reference import FEATURES
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


def test_parameter_free_model_and_default_sampler_use_the_supplied_space():
    from neuralqx.utils.frameworks.callable import CallableFramework

    def constant(params, x):
        return jnp.zeros(x.shape[:-1])

    def initialize(key, shape, dtype):
        assert shape == (1, 1)
        return {}

    framework = CallableFramework(apply_fn=constant, init_fn=initialize)
    v = VariationalState(hilbert=levels(), model=framework, n_samples=16, seed=7)
    np.testing.assert_allclose(v.to_array(), np.full(3, 1 / np.sqrt(3)), atol=1e-6)
    assert v.n_parameters == 0 and "n_parameters=0" in repr(v)


def test_nonindexable_space_can_sample_without_allocating_its_exact_basis():
    from tests.samplers.reference import levels as many_site_space

    h = many_site_space(2, 32)
    assert not h.is_indexable
    v = VariationalState(
        MetropolisLocal(h, n_chains=1),
        apply_fn=lambda p, x: jnp.sum(x, axis=-1) * p,
        parameters=jnp.asarray(0.01),
        n_samples=2,
        seed=17,
    )
    assert v.samples.shape == (1, 2, 32)
    with pytest.raises(RuntimeError, match="indexable"):
        v.to_array()


def model(v, x, *, gain=1):
    return gain * v["params"]["w"][x[..., 0].astype(jnp.int32)] + v["bias"]


def make_state(*, seed=13, **kw):
    options = dict(
        sampler=MetropolisLocal(levels(), n_chains=2),
        apply_fn=model,
        expects_variables=True,
        variables={
            "params": {"w": jnp.array([0.2 + 0.3j, -0.5j, 0.65 - 0.1j])},
            "bias": jnp.array(0.13),
        },
        training_kwargs={"gain": 2},
        n_samples=5,
        chunk_size=2,
        seed=seed,
    )
    options.update(kw)
    return VariationalState(**options)


@pytest.mark.parametrize("shape", [(), (5,), (2, 3), (2, 1, 3), (0, 2)])
def test_evaluation_preserves_sample_axes_and_external_variables(shape):
    v = make_state()
    labels = np.arange(np.prod(shape, dtype=int), dtype=np.int32).reshape(shape) % 3
    x = jnp.asarray(labels[..., None])
    expected = 2 * np.asarray(v.parameters["w"])[labels] + 0.13
    np.testing.assert_allclose(v.log_value(x), expected, atol=2e-6)
    np.testing.assert_allclose(v.apply(x), expected, atol=2e-6)
    np.testing.assert_allclose(
        v.apply_variables(dict(v.variables, bias=2.13), x), expected + 2, atol=2e-6
    )
    copy = v.training_kwargs
    copy["gain"] = 4
    assert v.training_kwargs["gain"] == 2


def test_exact_normalization_under_extreme_log_offsets_preserves_phase_and_batches():
    v = make_state()
    base = np.exp(2 * np.asarray(v.parameters["w"]) + 0.13)
    for normalize in (False, True):
        np.testing.assert_allclose(
            v.to_array(normalize),
            base / np.linalg.norm(base) if normalize else base,
            atol=1e-6,
        )
    v.model_state = {"bias": jnp.array(800.13 + 0.5j)}
    cached = v.samples
    np.testing.assert_allclose(
        v.to_array(chunk_size=1), base * np.exp(0.5j) / np.linalg.norm(base), atol=2e-5
    )
    assert v.samples is cached
    assert amplitudes_from_log_values(jnp.empty(0), normalize=True).shape == (0,)
    with pytest.raises(ValueError, match="leading dimension"):
        restore_log_values(jnp.ones(2), (3, 4))


def test_cache_refresh_discard_counters_and_rng_replay():
    a, b = make_state(), make_state()
    assert (
        a.n_parameters == 3
        and "6 real coordinates" in repr(a)
        and "adjusted to 6" in repr(a)
    )
    for discard in (0, 2):
        a.n_discard_per_chain = b.n_discard_per_chain = discard
        x, sa = a.sample()
        y, sb = b.sample()
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(
            jax.random.key_data(sa.rng), jax.random.key_data(sb.rng)
        )
        assert x is a.samples and x.shape == (2, 3, 1) and "shape=(2, 3, 1)" in repr(a)
        a.n_discard_per_chain = discard + 1
        assert a.samples is x
    a.n_samples = 9
    assert "cached_samples=None" in repr(a)
    assert a.samples.shape == (2, 5, 1) and a.sampling_ess == 10
    assert a.sample_measure is None and a.sample_weights is None
    a.reset()
    assert "cached_samples=None" in repr(a)


@pytest.mark.parametrize("form", ["state", "parameters", "variables"])
def test_transfer_updates_only_trainables_and_refreshes_sampler_probabilities(form):
    v = make_state()
    target = make_state(seed=29)
    target.model_state = {"bias": jnp.array(-1.0)}
    target_samples = target.samples
    v.parameters = {"w": jnp.array([1.0 + 1j, -0.2j, 0.44 + 0j])}
    if form == "state":
        result = target.transfer_weights(v)
    elif form == "parameters":
        result = target.transfer_weights(parameters=v.parameters)
    else:
        result = target.transfer_weights(variables=v.variables)
    assert result is target and target.model_state["bias"] == -1
    assert "cached_samples=None" in repr(target)
    np.testing.assert_allclose(
        target.log_value(jnp.arange(3)[:, None]), 2 * v.parameters["w"] - 1
    )
    sigma = target.sampler_state.sigma
    np.testing.assert_allclose(
        target.sampler_state.log_prob, 2 * target.log_value(sigma).real, atol=2e-6
    )
    assert target.samples is not target_samples


def test_failed_weight_or_tree_replacement_is_atomic():
    v = make_state()
    w = v.variables
    samples = v.samples
    for args in (
        {"source": v, "parameters": v.parameters},
        {"parameters": {"w": jnp.ones(2)}},
        {"parameters": {"other": jnp.ones(3)}},
    ):
        with pytest.raises((TypeError, ValueError)):
            v.transfer_weights(**args)
    with pytest.raises(ValueError, match="structure"):
        v.parameters = {"bad": 0}
    with pytest.raises(ValueError, match="structure"):
        v.variables = {"params": {"bad": 0}}
    assert v.variables is w and v.samples is samples
    v.variables = dict(w, bias=jnp.array(8.0))
    assert v.model_state["bias"] == 8 and "cached_samples=None" in repr(v)


@pytest.mark.parametrize(
    "invalid",
    [
        {"sampler": None, "hilbert": None},
        {"hilbert": levels(2)},
        {"n_samples": 0},
        {"n_discard_per_chain": -1},
        {"mutable": ["cache"]},
    ],
)
def test_invalid_state_construction_fails_before_sampling(invalid):
    with pytest.raises((ValueError, NotImplementedError)):
        make_state(**invalid)


def test_invalid_assignments_preserve_previous_samples_and_measure():
    v = make_state()
    cached = v.samples
    for attr, arg in (
        ("n_samples", -1),
        ("n_discard_per_chain", -1),
        ("samples", jnp.ones(3)),
        ("samples", 1),
    ):
        with pytest.raises(ValueError):
            setattr(v, attr, arg)
    for method in (v.apply, v.log_value):
        with pytest.raises(NotImplementedError):
            method(cached, mutable=True)
    for x in (jnp.array(0), jnp.ones((2, 2))):
        with pytest.raises(ValueError, match=r"Hilbert|trailing"):
            v.log_value(x)
    with pytest.raises(ValueError, match="importance"):
        v.set_samples(cached, log_density=jnp.zeros(cached.shape[:-1]))
    assert v.samples is cached
    vw, *_ = state_and_batch(importance=True)
    old = vw.sample_measure
    for x, density in (
        (cached, 0.0),
        (cached, jnp.ones(cached.shape[:-1], complex)),
        (cached, jnp.full(cached.shape[:-1], jnp.nan)),
        (jnp.ones(1), 0),
    ):
        with pytest.raises(ValueError):
            vw.set_samples(x, log_density=density)
    with pytest.raises(ValueError):
        vw.samples = cached
    with pytest.raises(ValueError, match="density"):
        vw.sampling_measure_for(cached)
    assert vw.sample_measure is old


@pytest.mark.parametrize("saved_batch", [False, True])
def test_checkpoint_continues_stream_and_evaluates_same_wavefunction(
    tmp_path, saved_batch
):
    v = make_state()
    x = v.samples
    path = v.save(
        tmp_path / "wave", include_samples=saved_batch, metadata={"purpose": "VQS test"}
    )
    expected, _ = v.sample()
    other = make_state(seed=421)
    other.load(path)
    np.testing.assert_allclose(other.to_array(), v.to_array(), atol=2e-6)
    if saved_batch:
        np.testing.assert_array_equal(other.samples, x)
    np.testing.assert_array_equal(other.sample()[0], expected)
    restored = VariationalState.from_file(
        path,
        model=model,
        sampler=v.sampler,
        variables=v.variables,
        expects_variables=True,
    )
    assert restored.training_kwargs == v.training_kwargs
    np.testing.assert_allclose(restored.to_array(), v.to_array(), atol=2e-6)
    np.testing.assert_array_equal(restored.sample()[0], expected)


@pytest.mark.parametrize("importance", [False, True])
def test_state_qgt_matrix_and_action_against_analytic_log_derivatives(importance):
    v, _, p, _ = state_and_batch(importance=importance)
    psi = wave(p)
    prob = abs(psi) ** 2 / np.sum(abs(psi) ** 2)
    jac = np.column_stack([FEATURES, 1.25 * np.eye(3), 0.75j * np.eye(3)])
    centered = jac - prob @ jac
    gram = (centered.conj().T @ (prob[:, None] * centered)).real
    for metric in (
        v.qgt(mode="complex", diag_shift=0.125),
        v.quantum_geometric_tensor(mode="complex", diag_shift=0.125),
    ):
        np.testing.assert_allclose(
            metric.to_dense(), gram + 0.125 * np.eye(7), atol=2e-6
        )
