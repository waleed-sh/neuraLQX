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


"""Restart numerical state with exact leaf types, random streams and atomic commits."""

import copy
import json
import zipfile

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.utils.io.serialization import CheckpointError
from neuralqx.utils.io.serialization import inspect_checkpoint
from neuralqx.utils.io.serialization import load_pytree
from neuralqx.utils.io.serialization import load_subtree
from neuralqx.utils.io.serialization import save_pytree
from neuralqx.utils.io.serialization.metadata import envelope
from neuralqx.utils.io.serialization.trees import describe_tree
from neuralqx.utils.io.serialization.trees import prepare_arrays
from neuralqx.utils.io.serialization.trees import rebuild_tree
from neuralqx.utils.io.serialization.trees import restore_targets


@pytest.mark.parametrize("implementation", ["threefry2x32", "rbg"])
def test_restart_preserves_rng_stream_scalar_types_weakness_and_empty_tensors(
    tmp_path, implementation
):
    key = jax.random.key(42, impl=implementation)
    empty_key = jax.random.split(key, 0)
    tree = {
        "keys": (key, empty_key),
        "scalars": [True, 12, 1.25, 2 - 3j, np.complex64(-4 + 3j), np.int16(9)],
        "tensors": {
            "strong": jnp.array(2, dtype=jnp.int32),
            "weak": jnp.array(3),
            "empty": jnp.empty((2, 0), jnp.int16),
            "host_empty": np.empty((0, 3), np.float64),
            "host": np.arange(6, dtype=np.int16).reshape(2, 3),
        },
        "nothing": ({}, None),
    }
    path = save_pytree(tmp_path / "snapshot", tree, metadata={"seed": 42})
    header = inspect_checkpoint(path)
    assert header["metadata"]["user"] == {"seed": 42}
    assert header["metadata"]["runtime"]["process_count"] == jax.process_count()
    result = load_pytree(path, tree)
    for got, exp in zip(result["scalars"], tree["scalars"], strict=True):
        assert type(got) is type(exp) and got == exp
    for name, value in tree["tensors"].items():
        got = result["tensors"][name]
        np.testing.assert_array_equal(got, value)
        assert got.dtype == value.dtype
        assert type(got) is type(value)
        if isinstance(value, jax.Array):
            assert got.weak_type == value.weak_type
    assert result["nothing"] == ({}, None)
    assert load_subtree(path, "nothing", tree["nothing"]) == ({}, None)
    for got, exp in zip(result["keys"], (key, empty_key), strict=True):
        assert (
            got.shape == exp.shape and str(jax.random.key_impl(got)) == implementation
        )
        np.testing.assert_array_equal(
            jax.random.key_data(got), jax.random.key_data(exp)
        )
    np.testing.assert_array_equal(
        jax.random.normal(result["keys"][0], (9,)), jax.random.normal(key, (9,))
    )


def test_failed_writes_preserve_previous_generation_and_release_ownership(
    tmp_path, monkeypatch
):
    from neuralqx.utils.io.serialization import storage

    original = {"x": jnp.arange(3)}
    path = save_pytree(tmp_path / "state", original)
    manifest = inspect_checkpoint(path)
    with pytest.raises(FileExistsError):
        save_pytree(path, {}, overwrite=False)
    lock = path.with_name(f".{path.name}.writer.lock")
    lock.touch()
    with pytest.raises(CheckpointError, match="writer lock"):
        save_pytree(path, {}, overwrite=True)
    assert lock.is_file()
    lock.unlink()
    with monkeypatch.context() as m:

        def disk_error(*args):
            raise OSError("disk full")

        m.setattr(storage, "write_archive", disk_error)
        with pytest.raises(OSError, match="disk full"):
            save_pytree(path, {}, overwrite=True)
    assert set(tmp_path.iterdir()) == {path} and inspect_checkpoint(path) == manifest
    np.testing.assert_array_equal(load_pytree(path, original)["x"], [0, 1, 2])
    save_pytree(path, {}, overwrite=True)
    assert load_pytree(path, {}) == {}
    assert inspect_checkpoint(path)["snapshot"] != manifest["snapshot"]
    with pytest.raises(CheckpointError, match="changed"):
        load_pytree(path, original, manifest=manifest)


def test_custom_pytree_keeps_static_definitions_and_bfloat16_observations(tmp_path):
    @jax.tree_util.register_pytree_node_class
    class Observation:
        def __init__(self, value, metadata):
            self.value, self.metadata = value, metadata

        def tree_flatten(self):
            return (self.value,), self.metadata

        @classmethod
        def tree_unflatten(cls, metadata, children):
            return cls(children[0], metadata)

    x = jnp.array([-2.25, 0, 0.125], dtype=jnp.bfloat16)
    metadata = (
        {"kind": "flux", "units": ["ℏ"]},
        x.sharding,
        np.square,
        np.dtype(np.float32),
    )
    path = save_pytree(tmp_path / "observables", Observation(x, metadata))
    restored = load_pytree(path, Observation(jnp.zeros_like(x), metadata))
    assert restored.value.dtype == jnp.bfloat16 and restored.metadata == metadata
    np.testing.assert_array_equal(restored.value, x)
    incompatible = ({"kind": "volume", "units": ["ℏ"]}, *metadata[1:])
    with pytest.raises(CheckpointError, match="structure"):
        load_pytree(path, Observation(x, incompatible))


def test_legacy_directory_can_be_restored_and_cannot_be_overwritten(tmp_path):
    payload = {"energy": np.array([2, 4], dtype=np.int16)}
    archive = save_pytree(tmp_path / "sealed", payload)
    legacy = tmp_path / "legacy.nqx"
    with zipfile.ZipFile(archive) as z:
        z.extractall(legacy)
    assert inspect_checkpoint(legacy) == inspect_checkpoint(archive)
    np.testing.assert_array_equal(
        load_subtree(legacy, "energy", payload["energy"]), [2, 4]
    )
    with pytest.raises(IsADirectoryError):
        save_pytree(legacy, payload, overwrite=True)
    prior = inspect_checkpoint(legacy)
    other = envelope("1" * 32, prior["metadata"])
    with pytest.raises(CheckpointError, match="changed"):
        load_pytree(legacy, payload, manifest=other)
    with pytest.raises(CheckpointError, match="subtree"):
        load_subtree(legacy, "absent", payload)
    with pytest.raises(CheckpointError, match=r"differ|mismatch|match"):
        load_subtree(legacy, "energy", np.array(2))


@pytest.mark.parametrize(
    "problem",
    [
        "absent",
        "not_zip",
        "not_json",
        "no_manifest",
        "wrong_format",
        "version",
        "checksum",
        "snapshot",
        "metadata",
    ],
)
def test_inspection_reports_incomplete_or_incompatible_archives(tmp_path, problem):
    path = tmp_path / "broken.nqx"
    if problem == "not_zip":
        path.write_bytes(b"incomplete")
    elif problem not in ("absent",):
        manifest = envelope("0" * 32, {})
        if problem == "snapshot":
            manifest = envelope("broken", {})
        if problem == "metadata":
            manifest = envelope("0" * 32, [])
        if problem == "version":
            manifest["format_version"] = "1"
        if problem == "wrong_format":
            manifest["format"] = "another"
        if problem == "checksum":
            manifest["metadata"]["value"] = 3
        with zipfile.ZipFile(path, "w") as archive:
            if problem != "no_manifest":
                archive.writestr(
                    "manifest.json",
                    "{" if problem == "not_json" else json.dumps(manifest),
                )
    with pytest.raises(CheckpointError):
        inspect_checkpoint(path)


@pytest.mark.parametrize(
    "value",
    [
        "not numeric",
        np.array(["words"]),
        np.array([object()]),
        jax.ShapeDtypeStruct((2,), jnp.float32),
        jax.ShapeDtypeStruct((), jax.random.key(0).dtype),
    ],
)
def test_unsupported_or_abstract_leaves_never_publish_checkpoints(tmp_path, value):
    with pytest.raises(CheckpointError):
        save_pytree(tmp_path / "bad", {"bad": value})
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "change", ["leaf_kind", "removed", "added", "tuple", "storage", "dtype", "shape"]
)
def test_schemas_identify_incompatible_paths_before_any_state_changes(change):
    tree = {"w": (np.array([1, 2], dtype=np.int16),)}
    schema, _ = prepare_arrays(tree)
    target = copy.deepcopy(tree)
    if change == "leaf_kind":
        target["w"] = (jnp.array([1, 2], dtype=jnp.int16),)
    if change == "removed":
        del target["w"]
    if change == "added":
        target["b"] = False
    if change == "tuple":
        target["w"] = list(target["w"])
    if change == "dtype":
        target["w"] = (np.zeros(2, dtype=np.float16),)
    if change == "shape":
        target["w"] = (np.zeros(3, dtype=np.int16),)
    if change == "storage":
        schema["leaves"][0]["storage_dtype"] = "float32"
    with pytest.raises(CheckpointError) as err:
        restore_targets(target, schema)
    assert "w" in str(err.value) or "b" in str(err.value)
    with pytest.raises(CheckpointError, match="manifest"):
        rebuild_tree(
            tree, describe_tree(tree), {"leaf_00000000": np.array([0], np.float32)}
        )
