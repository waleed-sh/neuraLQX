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


from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.utils.errors import SerializationError
from neuralqx.utils.errors import ValidationError
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field
from neuralqx.utils.struct import io as struct_io
from neuralqx.utils.struct import register_attrs_type
from neuralqx.utils.struct._internals import io as engine


class SavedState(Struct):
    values: object
    count: jax.Array
    mode: str = field(static=True, default="sum")
    cache: dict = field(pytree=False, default_factory=dict)
    width: int = field(
        static=True, init=False, derived=lambda self: self.values.shape[-1]
    )


class OtherState(Struct):
    values: object


class TaggedValues:
    def __init__(self, values, tag):
        self.values = values
        self.tag = tag


register_attrs_type(TaggedValues, node_fields=("values",), static_fields=("tag",))


def make_state(dtype=np.float64):
    return SavedState(np.array([1, 2, 3], dtype=dtype), jnp.array(7, dtype=jnp.int32))


@pytest.mark.parametrize("suffix", ["", ".zip"])
@pytest.mark.parametrize(
    "dtype", [np.float32, np.float64, np.complex128, np.int64, np.bool_, jnp.bfloat16]
)
def test_file_round_trip_preserves_values_metadata_and_derived_fields(
    tmp_path, suffix, dtype
):
    original = make_state(dtype)
    original.cache["temporary"] = object()
    path = tmp_path / "new-parent" / f"state{suffix}"
    assert original.export(path) == path
    restored = SavedState.load(path)
    assert isinstance(restored.values, jax.Array)
    assert restored.values.dtype == jax.dtypes.canonicalize_dtype(original.values.dtype)
    # The bundle itself retains its source precision across runtime policies.
    host = engine._read_bundle(path)
    stored = host["array_data"][host["manifest"]["fields"]["values"]["name"]]
    assert stored.dtype == original.values.dtype
    np.testing.assert_array_equal(stored, original.values)
    np.testing.assert_array_equal(restored.values, original.values)
    assert int(restored.count) == 7
    assert restored.mode == "sum"
    assert restored.width == 3
    assert restored.cache == {}
    assert restored.cache is not original.cache
    transformed = jax.jit(lambda value: value.replace(values=2 * value.values))(
        restored
    )
    np.testing.assert_array_equal(transformed.values, 2 * np.asarray(restored.values))
    if suffix:
        with zipfile.ZipFile(path) as archive:
            assert set(archive.namelist()) == {"manifest.json", "arrays.npz"}
    else:
        assert {item.name for item in path.iterdir()} == {"manifest.json", "arrays.npz"}


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_overwrite_is_explicit_and_failure_leaves_original_readable(
    tmp_path, suffix, monkeypatch
):
    path = make_state().export(tmp_path / f"state{suffix}")
    updated = make_state().replace(count=jnp.array(9, dtype=jnp.int32))
    with pytest.raises(FileExistsError):
        updated.export(path)
    assert int(SavedState.load(path).count) == 7
    updated.export(path, overwrite=True)
    assert int(SavedState.load(path).count) == 9

    def fail_write(*args):
        raise OSError("simulated disk failure")

    monkeypatch.setattr(engine, "write_bundle", fail_write)
    with pytest.raises(OSError, match="simulated disk failure"):
        make_state().export(path, overwrite=True)
    assert int(SavedState.load(path).count) == 9
    assert not list(tmp_path.glob(".tmp_struct_*"))


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_failed_final_rename_preserves_previous_bundle(tmp_path, suffix, monkeypatch):
    path = make_state().export(tmp_path / f"state{suffix}")
    original_replace = engine.os.replace

    def fail_install(source, destination):
        if Path(source).name in {"bundle", "bundle.zip"}:
            raise OSError("simulated rename failure")
        return original_replace(source, destination)

    monkeypatch.setattr(engine.os, "replace", fail_install)
    with pytest.raises(OSError, match="simulated rename failure"):
        make_state().export(path, overwrite=True)
    np.testing.assert_array_equal(SavedState.load(path).values, [1, 2, 3])
    assert not list(tmp_path.glob(".tmp_struct_*"))


def test_failed_rollback_retains_recoverable_backup(tmp_path, monkeypatch):
    path = make_state().export(tmp_path / "state")
    original_replace = engine.os.replace

    def fail_install_and_restore(source, destination):
        if Path(source).name in {"bundle", "previous"}:
            raise OSError("simulated rename failure")
        return original_replace(source, destination)

    monkeypatch.setattr(engine.os, "replace", fail_install_and_restore)
    with pytest.raises(OSError, match=r"previous bundle.*remains at"):
        make_state().export(path, overwrite=True)
    (backup,) = tmp_path.glob(".tmp_struct_*/previous")
    assert int(SavedState.load(backup).count) == 7


def test_nested_registered_pytree_and_supported_containers(tmp_path):
    payload = {
        "state": make_state(),
        "adapter": TaggedValues(jnp.array([2.0, 4.0]), "flux"),
        "scalars": (None, True, 4, 2.5, 1 + 2j, Path("results")),
        "sets": [{1, 2}, frozenset({3, 4})],
        "empty": np.zeros((0, 3), dtype=np.float32),
        "scalar": np.array(42, dtype=np.int64),
    }
    restored = struct_io.load(struct_io.export(payload, tmp_path / "nested.zip"))
    assert isinstance(restored["state"], SavedState)
    assert isinstance(restored["adapter"], TaggedValues)
    assert restored["adapter"].tag == "flux"
    np.testing.assert_array_equal(restored["adapter"].values, [2, 4])
    assert restored["scalars"] == payload["scalars"]
    assert restored["sets"] == payload["sets"]
    assert restored["empty"].shape == (0, 3)
    assert restored["scalar"].shape == ()
    assert int(restored["scalar"]) == 42


@pytest.mark.parametrize("suffix", ["", ".zip"])
def test_existing_version_one_bundle_loads_without_rewriting(tmp_path, suffix):
    state = make_state().to_state_dict()
    arrays = state.pop("array_data")
    path = tmp_path / f"legacy{suffix}"
    if suffix:
        import io

        buffer = io.BytesIO()
        np.savez_compressed(buffer, **arrays)
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", json.dumps(state))
            archive.writestr("arrays.npz", buffer.getvalue())
    else:
        path.mkdir()
        (path / "manifest.json").write_text(json.dumps(state))
        np.savez_compressed(path / "arrays.npz", **arrays)
    np.testing.assert_array_equal(SavedState.load(path).values, [1, 2, 3])


@pytest.mark.parametrize(
    "corruption", ["version", "missing", "dtype", "shape", "scalar_shape", "metadata"]
)
def test_file_and_memory_loads_validate_payloads(tmp_path, corruption):
    state = make_state().to_state_dict()
    name = next(iter(state["array_data"]))
    if corruption == "version":
        state["version"] = 999
    elif corruption == "metadata":
        state["arrays"] = None
    elif corruption == "missing":
        state["array_data"].pop(name)
    elif corruption == "dtype":
        state["array_data"][name] = np.ones(3, dtype=np.int16)
    elif corruption == "shape":
        state["array_data"][name] = np.ones(4, dtype=np.float64)
    else:
        scalar = next(
            key for key, meta in state["arrays"].items() if meta["shape"] == []
        )
        state["array_data"][scalar] = state["array_data"][scalar].reshape(1)
    with pytest.raises(SerializationError):
        SavedState.from_state_dict(state)
    arrays = state.pop("array_data")
    engine.write_bundle(tmp_path, state, arrays)
    with pytest.raises(SerializationError):
        SavedState.load(tmp_path)


def test_root_type_guard_covers_structs_and_builtin_payloads(tmp_path):
    with pytest.raises(SerializationError, match="Expected OtherState"):
        OtherState.load(make_state().export(tmp_path / "state"))
    with pytest.raises(SerializationError, match="Expected SavedState"):
        SavedState.load(struct_io.export(3, tmp_path / "number"))


def test_missing_bundle_and_unsupported_values(tmp_path):
    with pytest.raises(FileNotFoundError):
        SavedState.load(tmp_path / "absent")
    for value in (object(), np.array([object()], dtype=object), jax.random.key(0)):
        with pytest.raises(SerializationError):
            struct_io.export(value, tmp_path / "unsupported")
        assert not (tmp_path / "unsupported").exists()


def test_reconstruction_defaults_and_validators_without_post_init(tmp_path):
    calls = []

    class Checked(Struct):
        values: object
        scale: int = field(static=True, validator=lambda value: value > 0)
        cache: object = field(pytree=False, default_factory=dict)

        def __post_init__(self):
            calls.append("constructed")

    state = Checked(jnp.array([1.0]), 2)
    restored = Checked.load(state.export(tmp_path / "checked"))
    assert calls == ["constructed"]
    assert restored.cache == {}
    payload = state.to_state_dict()
    payload["manifest"]["fields"]["scale"] = -1
    with pytest.raises(ValidationError):
        Checked.from_state_dict(payload)


def test_importable_class_loads_in_a_fresh_process(tmp_path):
    module = tmp_path / "saved_types.py"
    module.write_text(
        "from neuralqx.utils.struct import Struct, field\n"
        "class Portable(Struct):\n"
        "    values: object\n"
        "    label: str = field(static=True, default='flux')\n"
    )
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "import numpy as np\n"
        "from saved_types import Portable\n"
        "Portable(np.array([1., 2.])).export(sys.argv[2])\n"
    )
    path = tmp_path / "state.zip"
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path), str(path)],
        check=True,
        timeout=60,
    )
    script = (
        "import sys\n"
        "sys.path.insert(0, sys.argv[1])\n"
        "from neuralqx.utils.struct.io import load\n"
        "state = load(sys.argv[2])\n"
        "assert state.label == 'flux'\n"
        "assert state.values.tolist() == [1., 2.]\n"
    )
    subprocess.run(
        [sys.executable, "-B", "-c", script, str(tmp_path), str(path)],
        check=True,
        timeout=60,
    )
