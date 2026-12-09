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


"""Schema evolution, custom pytree adapters and reconstruction failures."""

import inspect

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.utils import struct
from neuralqx.utils.errors import SerializationError
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field
from neuralqx.utils.struct import io


class SignedVector:
    """An ordinary JAX-registered class supplies its own serialization tree."""

    def __init__(self, x, sign):
        self.x = x
        self.sign = sign

    def tree_flatten(self):
        return ((self.x,), self.sign)

    @classmethod
    def tree_unflatten(cls, sign, children):
        return cls(children[0], sign)


def test_user_tree_implementation_can_be_registered_by_jax_before_export(tmp_path):
    jax.tree_util.register_pytree_node_class(SignedVector)
    x = SignedVector(jnp.arange(4), -1)
    py = io.to_python(x)
    assert py["aux"] == -1
    np.testing.assert_array_equal(py["children"][0], np.arange(4))
    restored = io.load(io.export(x, tmp_path / "portable"))
    assert type(restored) is SignedVector and restored.sign == -1
    np.testing.assert_array_equal(
        jax.jit(lambda v: v.sign * v.x)(restored), -np.arange(4)
    )


def test_external_adapter_can_restore_objects_without_a_keyword_constructor():
    class OnlyPositional:
        def __init__(self, x, /):
            self.x = x

    struct.register_attrs_type(OnlyPositional, node_fields=("x",))
    obj = OnlyPositional(jnp.array([3, 5]))
    restored = jax.tree.map(lambda x: -x, obj)
    np.testing.assert_array_equal(restored.x, [-3, -5])
    assert (
        struct.resolve_pytree_spec(struct.class_ref(OnlyPositional)).cls
        is OnlyPositional
    )


@pytest.mark.parametrize(
    "ref",
    [
        "malformed",
        "builtins:nonexistent",
        "builtins:sum",
        "nonexistent_nqx_module:Type",
    ],
)
def test_unresolvable_class_references_have_serialization_diagnostics(ref):
    with pytest.raises(SerializationError):
        struct.resolve_class(ref)


@pytest.mark.parametrize(
    "change",
    [
        "no_array_data",
        "wrong_array_data",
        "missing",
        "dtype",
        "shape",
        "unknown",
        "reference",
        "list_root",
        "list_legacy",
        "malformed",
        "wrong_class",
    ],
)
def test_portable_tree_rejects_bad_schema_at_the_field_that_owns_it(change):
    original = io.to_state_dict(jnp.arange(3, dtype=jnp.int32))
    manifest = original["manifest"]
    if change == "no_array_data":
        original.pop("array_data")
    elif change == "wrong_array_data":
        original["array_data"] = []
    elif change == "missing":
        manifest["name"] = "not-present"
    elif change == "dtype":
        manifest["dtype"] = "float32"
    elif change == "shape":
        manifest["shape"] = [99]
    elif change == "unknown":
        manifest["__kind__"] = "new_value"
    elif change == "reference":
        original["manifest"] = {
            "__kind__": "struct",
            "type": "builtins:dict",
            "fields": {},
        }
    elif change == "list_root":
        original["manifest"] = [2, 4]
    elif change == "list_legacy":
        original["manifest"] = [2, {"__kind__": "complex", "real": 1, "imag": 2}]
        assert io.from_state_dict(original) == [2, 1 + 2j]
        return
    elif change == "malformed":
        original["manifest"] = object()
    with pytest.raises(SerializationError):
        io.from_state_dict(
            original,
            expected_cls=Struct if change in ("wrong_class", "list_root") else None,
        )


def test_missing_required_fields_and_missing_custom_decoder_cannot_silently_restore_defaults(
    tmp_path,
):
    class Transient(Struct):
        required: int
        temp: object = field(pytree=False)

    t = Transient(3, object())
    payload = t.to_state_dict()
    with pytest.raises(SerializationError, match="not serialized"):
        io.from_state_dict(payload)
    del payload["manifest"]["fields"]["required"]
    with pytest.raises(SerializationError, match="Missing serialized"):
        io.from_state_dict(payload)
    with pytest.raises(SerializationError, match="Missing field"):
        Transient.__struct_unflatten__({})

    class OneWay:
        pass

    struct.register_attrs_type(OneWay, node_fields=(), serializer=lambda obj: {"id": 2})
    with pytest.raises(SerializationError, match="deserializer"):
        io.load(io.export(OneWay(), tmp_path / "oneway"))


def test_constructor_hooks_validate_arity_required_fields_and_static_cache_metadata():
    class Custom(Struct):
        tag: int
        check: int = field(static=True, init=False, derived=lambda: 15)

        def __init__(self, **kw):
            self._init_fields(**kw)

    assert Custom(tag=2).check == 15
    with pytest.raises(TypeError, match="derived"):
        Custom(tag=4, check=5)

    class Plain(Struct):
        data: object
        table: object = field(default_factory=dict, kw_only=True)

    assert "default" in str(inspect.signature(Plain.__init__))
    with pytest.raises(TypeError, match="multiple"):
        Plain(1, data=2)
    with pytest.raises(TypeError, match="unexpected"):
        Plain(data=2, unknown=3)

    class Invalid(Struct):
        cache: object = field(init=False)

    with pytest.raises(TypeError, match="no default"):
        Invalid()

    class BadConvert(Struct):
        values: object = field(converter=lambda: 0)

    with pytest.raises(TypeError, match="positional"):
        BadConvert(2)

    class BadDerive(Struct):
        derived: int = field(static=True, init=False, derived=lambda a, b: 1)

    with pytest.raises(TypeError, match="positional"):
        BadDerive()


def test_unary_numpy_converters_and_validation_under_transformations():
    class Mode(Struct):
        value: object = field(converter=np.negative)

    source = np.array([2, 4])
    m = Mode(source)
    np.testing.assert_array_equal(source, [2, 4])
    np.testing.assert_array_equal(m.value, [-2, -4])

    class Nested(Struct):
        config: object
        scale: int = field(
            static=True, init=False, derived=lambda s: int(jnp.sum(s.config["w"][0]))
        )

    x = Nested({"w": [jnp.array([2, 3])]})
    # Explicit reads of host-only derived metadata still require concrete values.
    assert jax.jit(lambda q: q)(x).scale == 5
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.jit(lambda q: q.scale)(x)
