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


"""Compiled row estimators, their pullbacks, and zero-weight padding."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.vqs.estimators.kernels import compact_connections
from neuralqx.vqs.estimators.kernels import local_values_from_connections
from neuralqx.vqs.expectation.forces import _expect_and_forces_from_connections_kernel

from .reference import FEATURES
from .reference import reference
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("flatten_connections", [False, True])
def test_compiled_connection_rows_and_fused_force_match_covariance(flatten_connections):
    state, (_, _, c), p, labels = state_and_batch(chains=2)
    x = state.samples.reshape(-1, 1)
    xp, mel = c.get_conn_padded(x)
    xp = jnp.where(mel[..., None] != 0, xp, -999)
    if flatten_connections:
        xp = xp.reshape(-1, 1)
        mel = mel.reshape(-1)
    rows = local_values_from_connections(
        state.apply_variables_kernel, state.variables, x, xp, mel, chunk_size=5
    )
    local, mean = reference("hermitian", p, power=2)
    np.testing.assert_allclose(rows, local[labels.ravel()], atol=2e-6)
    stats, force = _expect_and_forces_from_connections_kernel(
        state.apply_variables_kernel,
        state.merge_variables_kernel,
        state.variables,
        state.parameters,
        state.model_state,
        x,
        xp,
        mel,
        labels.shape,
        5,
    )
    prob = abs(wave(p)) ** 2 / sum(abs(wave(p)) ** 2)
    np.testing.assert_allclose(stats.mean, mean, atol=2e-6)
    np.testing.assert_allclose(
        force["field"], np.vdot(FEATURES, prob * (local - mean)), atol=2e-6
    )


@pytest.mark.parametrize("count", [0, 1, 7, 512])
def test_compact_padded_rows_preserve_exact_owners_complex_entries_and_nans(count):
    xp = jnp.arange(512).reshape(32, 16, 1)
    data = np.zeros(512, dtype=complex)
    positions = np.random.default_rng(413).choice(512, count, replace=False)
    data[positions] = np.arange(count) + 1j
    if count:
        data[positions[0]] = np.nan + 1j
    packed = compact_connections(xp, jnp.array(data.reshape(32, 16)))
    if count == 512:
        assert packed is None
        return
    states, mels, owners = map(np.asarray, packed)
    active = mels != 0
    selected = states[active, 0]
    np.testing.assert_array_equal(selected, np.sort(positions))
    np.testing.assert_array_equal(mels[active], data[selected])
    np.testing.assert_array_equal(owners[active], selected // 16)
    assert jax.jit(lambda m: compact_connections(xp, m) is None)(
        jnp.array(data.reshape(32, 16))
    )


def test_connected_batches_with_an_incompatible_source_count_are_rejected():
    state, (_, _, c), _, _ = state_and_batch()
    x = state.samples.reshape(-1, 1)
    xp, mel = c.get_conn_padded(x)
    with pytest.raises(ValueError, match="batch"):
        local_values_from_connections(
            state.apply_variables_kernel,
            state.variables,
            x,
            xp[:-1],
            mel[:-1],
            chunk_size=None,
        )


@pytest.mark.parametrize("chunk", [None, 127])
def test_padded_reductions_and_pullbacks_reuse_the_executable_and_repeat_bitwise(chunk):
    # Many contributions per source exercise the device reduction tree.
    # This test also runs on GPUs without requiring host callbacks or flags.
    rng = np.random.default_rng(38)
    x = rng.normal(size=(53, 5)).astype(np.float32)
    xp = rng.normal(size=(53, 257, 5)).astype(np.float32)
    p = rng.normal(size=5).astype(np.float32) * 0.1
    entries = rng.normal(size=xp.shape[:2]).astype(np.float32)
    u = rng.random(size=entries.shape)
    delta = xp.astype(np.float64) - x[:, None, :]

    def model(params, samples):
        return (params * samples).sum(axis=-1)

    def evaluate(params, inputs, targets, mels):
        rows = local_values_from_connections(
            model, params, inputs, targets, mels, chunk_size=chunk
        )
        return rows.mean(), rows

    run = jax.jit(jax.value_and_grad(evaluate, has_aux=True))
    run(p, x, xp, entries)
    for density in (0.0, 0.03, 0.7, 1.0):
        mels = np.where(u < density, entries, np.float32(0))
        targets = np.where((mels != 0)[..., None], xp, np.float32(np.nan))
        with jax.no_tracing():
            result = run(p, x, targets, mels)
        (_, rows), grad = result
        coefficients = mels * np.exp(delta @ p)
        expected_grad = (delta * coefficients[..., None]).sum(axis=1).mean(axis=0)
        np.testing.assert_allclose(rows, coefficients.sum(axis=1), atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(grad, expected_grad, atol=2e-5, rtol=2e-5)
        expected = [np.asarray(v).tobytes() for v in jax.tree.leaves(result)]
        for _ in range(5):
            repeat = run(p, x, targets, mels)
            assert [
                np.asarray(v).tobytes() for v in jax.tree.leaves(repeat)
            ] == expected
