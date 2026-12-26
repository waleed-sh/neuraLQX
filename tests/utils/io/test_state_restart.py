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


"""Resuming a variational state preserves the measured distribution and random streams."""

import json
import zipfile

import jax.numpy as jnp
import numpy as np
import pytest

import jax
import neuralqx as nqx
from neuralqx.utils.io.serialization import CheckpointError
from neuralqx.utils.io.serialization import inspect_checkpoint
from neuralqx.utils.io.serialization import save_pytree
from neuralqx.utils.io.serialization.metadata import envelope
from neuralqx.utils.io.serialization.registry import decode_config
from neuralqx.utils.io.serialization.registry import encode_config
from tests.utils.io.test_diagnostics import make_state


def edit_snapshot(path, edit):
    # Re-seal the metadata to exercise semantic compatibility checks after checksum validation.
    with zipfile.ZipFile(path) as old:
        members = {name: old.read(name) for name in old.namelist()}
    m = json.loads(members["manifest.json"])
    edit(m["metadata"])
    members["manifest.json"] = json.dumps(
        envelope(m["snapshot"], m["metadata"])
    ).encode()
    with zipfile.ZipFile(path, "w") as new:
        for name, data in members.items():
            new.writestr(name, data)


@pytest.mark.parametrize("cached", [False, True])
@pytest.mark.parametrize("importance", [False, True])
def test_load_and_from_file_replay_next_draw_and_preserve_frozen_proposal(
    tmp_path, cached, importance
):
    policy = (
        nqx.sampler.ImportanceSampling(exponent=1.3, adaptive=False)
        if importance
        else False
    )
    state = make_state(importance=policy)
    samples = state.samples
    logw = state.log_value(samples)
    weights = state.sample_weights
    path = state.save(tmp_path / "state", include_samples=cached)
    expected_next = state.sample()[0]
    restored = nqx.vqs.VariationalState.from_file(path)
    np.testing.assert_array_equal(restored.log_value(samples), logw)
    if cached:
        np.testing.assert_array_equal(restored.samples, samples)
        if importance:
            np.testing.assert_allclose(restored.sample_weights, weights)
            ratio = np.exp(
                2 * np.real(np.asarray(logw))
                - np.asarray(restored.sample_measure.log_density)
            )
            np.testing.assert_allclose(
                restored.sample_weights, ratio / ratio.sum(), rtol=3e-6
            )
        else:
            assert restored.sample_weights is None
    np.testing.assert_array_equal(restored.sample()[0], expected_next)


@pytest.mark.parametrize(
    "bad",
    [
        "n_samples",
        "chunk_size",
        "configuration_size",
        "sigma_shape",
        "framework",
        "hilbert_size",
        "sample_partitions",
    ],
)
def test_failed_state_restore_is_atomic_and_identifies_bad_saved_settings(
    tmp_path, bad
):
    source = make_state()
    _ = source.samples
    path = source.save(tmp_path / "state", include_samples=True)

    def change(meta):
        info = meta["user"]
        if bad in ("n_samples", "chunk_size"):
            settings = decode_config(info["settings"])
            settings[bad] = 0
            info["settings"] = encode_config(settings)
        elif bad in ("configuration_size", "sigma_shape"):
            key = (
                "['samples']"
                if bad == "configuration_size"
                else "['sampler_state']['sigma']"
            )
            leaf = next(leaf for leaf in meta["tree"]["leaves"] if leaf["path"] == key)
            leaf["shape"][-1] += 1
        elif bad == "framework":
            info[bad] = "unrelated"
        else:
            info[bad] += 1

    edit_snapshot(path, change)
    target = make_state()
    before = target.__dict__.copy()
    with pytest.raises(CheckpointError):
        target.load(path)
    assert before.keys() == target.__dict__.keys() and all(
        target.__dict__[k] is v for k, v in before.items()
    )


@pytest.mark.parametrize(
    "mode,seed", [("unsupported", None), ("restart", None), ("continue", 34)]
)
def test_resume_cannot_ambiguously_reset_the_sampler_stream(tmp_path, mode, seed):
    state = make_state()
    path = state.save(tmp_path / "state")
    with pytest.raises(ValueError):
        state.load(path, sampler_mode=mode, sampler_seed=seed)


def test_checkpoint_type_and_version_provenance(tmp_path):
    state = make_state()
    other = save_pytree(tmp_path / "ordinary", {"x": np.ones(2)})
    with pytest.raises(CheckpointError, match="variational state"):
        state.load(other)
    path = state.save(tmp_path / "state")
    edit_snapshot(path, lambda m: m["runtime"]["versions"].update(neuralqx="0.1.0"))
    with pytest.warns(RuntimeWarning, match="0.1.0"):
        result = nqx.vqs.VariationalState.from_file(path)
    np.testing.assert_array_equal(
        result.log_value(jnp.array([[0], [1]])), state.log_value(jnp.array([[0], [1]]))
    )


@pytest.mark.parametrize("per_rank_keys", [False, True])
def test_remapping_saved_root_keys_to_one_process_requires_a_shared_stream(
    per_rank_keys,
):
    from neuralqx.utils.io.serialization.variational import _local_sampler_key

    seed = jax.random.key(12, impl="rbg")
    keys = jax.random.split(seed, 3) if per_rank_keys else jnp.broadcast_to(seed, (3,))
    if per_rank_keys:
        with pytest.raises(CheckpointError, match=r"different process count.*restart"):
            _local_sampler_key(keys, {"process_sampler_keys": True})
    else:
        restored = _local_sampler_key(keys, {"process_sampler_keys": True})
        assert str(jax.random.key_impl(restored)) == "rbg"
        np.testing.assert_array_equal(
            jax.random.bits(restored, (9,)), jax.random.bits(seed, (9,))
        )


def test_adaptive_checkpoint_preserves_frozen_measure_and_next_probe(tmp_path):
    from tests.operators.reference import MatrixRows

    sampler_policy = nqx.sampler.ImportanceSampling(
        exponent=1.35, update_every=1, probes=1
    )
    original = make_state(importance=sampler_policy)
    original.n_samples = 32
    charge = MatrixRows(
        original.hilbert, jnp.diag(jnp.array([0.0, 1.0])), hermitian=True
    )
    batch = np.asarray(original.samples)[..., 0]
    weights = np.asarray(original.sample_weights)
    old_exponent = float(original.sample_measure.exponent)
    expected_mean = np.sum(weights * batch)
    stats, gradient = original.expect_and_grad(charge)
    np.testing.assert_allclose(stats.mean, expected_mean, atol=2e-6)
    path = original.save(tmp_path / "adaptive", include_samples=True)
    restored = nqx.vqs.VariationalState.from_file(path)
    np.testing.assert_array_equal(restored.sample_measure.exponent, old_exponent)
    np.testing.assert_array_equal(
        restored.sampling_exponent, original.sampling_exponent
    )
    probe_key = jax.random.key_data(original._importance_key)
    repeated, restored_gradient = restored.expect_and_grad(charge)
    np.testing.assert_allclose(repeated.mean, expected_mean, atol=2e-6)
    np.testing.assert_array_equal(
        jax.random.key_data(restored._importance_key), probe_key
    )
    for left, right in zip(
        jax.tree.leaves(restored_gradient), jax.tree.leaves(gradient), strict=True
    ):
        np.testing.assert_array_equal(left, right)

    np.testing.assert_array_equal(restored.sample()[0], original.sample()[0])
    assert restored.sample_measure.batch_id == original.sample_measure.batch_id
    for state in (original, restored):
        state.expect_and_grad(charge)
    np.testing.assert_array_equal(
        restored.sampling_exponent, original.sampling_exponent
    )
    np.testing.assert_array_equal(
        jax.random.key_data(restored._importance_key),
        jax.random.key_data(original._importance_key),
    )


def test_legacy_state_without_estimator_key_keeps_target_stream_and_defers_first_sample(
    tmp_path,
):
    from neuralqx.utils.io.serialization.variational import _payload

    sampler = make_state().sampler
    model = nqx.nn.MLP(sampler.hilbert.size, hidden_features=(4,), rngs=6)
    original = nqx.vqs.VariationalState(
        sampler, model, n_samples=8, seed=37, _defer_sampler_initialization=True
    )
    saved = original.save(tmp_path / "source")
    assert original._samples is None and original._sampler_state is None
    description = inspect_checkpoint(saved)["metadata"]["user"]
    assert not description["sampler_initialized"]
    # Older files predate the estimator PRNG stream. Write a matching payload
    # and schema so compatibility is checked by the normal archive reader.
    payload = _payload(original, include_samples=False)
    payload.pop("estimator_key")
    old = save_pytree(tmp_path / "old", payload, metadata=description)
    target = nqx.vqs.VariationalState(sampler, model, n_samples=8, seed=91)
    own_estimator = jax.random.key_data(target._estimator_key)
    target.load(old)
    assert target._samples is None and target._sampler_state is None
    np.testing.assert_array_equal(
        jax.random.key_data(target._estimator_key), own_estimator
    )
    np.testing.assert_array_equal(target.samples, original.samples)
