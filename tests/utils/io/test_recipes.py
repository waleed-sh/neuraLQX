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


"""Checkpoint recipes preserve constructor semantics, activation contracts and codec versions."""

import json
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
import pytest
from flax.core import FrozenDict

import jax
import neuralqx as nqx
from neuralqx.utils.io.serialization.errors import ReconstructionError
from neuralqx.utils.io.serialization.registry import component_description
from neuralqx.utils.io.serialization.registry import decode_config
from neuralqx.utils.io.serialization.registry import encode_config
from neuralqx.utils.io.serialization.registry import register_codec


def roundtrip(value):
    return decode_config(json.loads(json.dumps(encode_config(value), allow_nan=False)))


@pytest.mark.parametrize(
    "raw",
    [
        None,
        False,
        4,
        "λ",
        b"\x00\xff",
        float("inf"),
        float("-inf"),
        float("nan"),
        complex(0.25, -3),
        complex(float("nan"), 2),
        np.int16(22),
        np.array([0, 5], np.int16),
        np.array([3j], np.complex64),
        jnp.arange(4, dtype=jnp.int16),
        jnp.array(2.5),
        np.dtype("float32"),
        np.int8,
        float,
    ],
)
def test_recipe_json_round_trip_preserves_values_types_and_weak_promotion(raw):
    saved = roundtrip(raw)
    if isinstance(raw, type) or isinstance(raw, np.dtype):
        assert saved == np.dtype(raw)
    elif raw is None or isinstance(raw, (str, bytes)):
        assert saved == raw
    else:
        np.testing.assert_equal(np.asarray(saved), np.asarray(raw))
        assert type(saved) is type(raw)
        if isinstance(raw, jax.Array):
            assert saved.weak_type == raw.weak_type and saved.dtype == raw.dtype


def test_nested_frozen_map_round_trips_nonstring_keys_and_container_types():
    payload = FrozenDict({(2, 1): [b"x", {"x": np.complex64(2j)}]})
    result = roundtrip(payload)
    assert type(result) is FrozenDict and result == payload


def test_component_recipes_resolve_exact_type_and_version(monkeypatch):
    from neuralqx.utils.io.serialization import registry

    # Restore the global extension registry after exercising user replacements.
    monkeypatch.setattr(registry, "_BY_TYPE", registry._BY_TYPE.copy())
    monkeypatch.setattr(registry, "_BY_NAME", registry._BY_NAME.copy())

    @dataclass
    class Scale:
        factor: float

    class Other(Scale):
        pass

    codec = dict(name="tests.scale", encode=lambda s: s.factor, decode=Scale)
    register_codec(Scale, **codec, version=2)
    a = Scale(2.0)
    encoded = encode_config(a)
    assert encoded["version"] == 2 and roundtrip(a) == a
    with pytest.raises(ValueError):
        register_codec(Scale, **codec)
    for kwargs in ({"name": ""}, {"encode": None}, {"version": False}, {"version": 0}):
        with pytest.raises(TypeError):
            register_codec(Scale, **(codec | kwargs))
    register_codec(Scale, **(codec | dict(name="tests.renamed")), replace=True)
    with pytest.raises(ReconstructionError, match="Missing"):
        decode_config(encoded)
    register_codec(
        Other, **(codec | dict(name="tests.renamed", decode=Other)), replace=True
    )
    assert component_description(a)["recipe"] is None
    other = encode_config(Other(3))
    with pytest.raises(ReconstructionError, match="version"):
        decode_config(other | dict(version=77))


def test_activation_reconstruction_preserves_real_and_imaginary_action():
    f = nqx.nn.get_activation("tanh")
    restored = roundtrip(f)
    x = jnp.array([-2.0, 0.0, 1.0])
    np.testing.assert_allclose(restored(x), np.tanh(np.asarray(x)), rtol=1e-6)
    split = nqx.nn.reim(f)
    z = x + 1j * (1 + x)
    np.testing.assert_allclose(roundtrip(split)(z), split(z))
    recipe = encode_config(f)
    with pytest.raises(ReconstructionError, match="activation"):
        decode_config(recipe | dict(elementwise=not recipe["elementwise"]))
    assert component_description(lambda x: x)["requires_template"]


@pytest.mark.parametrize(
    "bad",
    [
        ["bad"],
        {"kind": "future"},
        {"kind": "array", "shape": [2], "dtype": "float32", "data": 1},
        {"kind": "array", "shape": [], "dtype": "object", "data": 3},
    ],
)
def test_malformed_configuration_fails_before_building_components(bad):
    with pytest.raises(ReconstructionError):
        decode_config(bad)


def test_unsupported_recipes_need_explicit_template():
    with pytest.raises(ReconstructionError):
        encode_config(np.array([object()]))
    with pytest.raises(ReconstructionError):
        encode_config(object())


@pytest.mark.parametrize("shape", [(0,), (0, 2), (3, 0, 5), (0, 3, 0)])
@pytest.mark.parametrize("backend", [np, jnp], ids=["numpy", "jax"])
def test_empty_constructor_arrays_preserve_every_declared_axis(shape, backend):
    x = backend.empty(shape, dtype=np.int16)
    restored = roundtrip(x)
    assert (
        type(restored) is type(x)
        and restored.dtype == x.dtype
        and restored.shape == shape
    )
    if shape == (3, 0, 5):
        with pytest.raises(ReconstructionError):
            decode_config(encode_config(x) | {"shape": [2, 0, 5]})


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_numpy_complex_recipe_remains_a_typed_scalar(dtype):
    x = dtype(1.0 - 0.125j)
    restored = roundtrip(x)
    assert type(restored) is dtype and restored == x
