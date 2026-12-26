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


"""NeuraLQX record semantics under differentiation, batching, reconstruction and persistence."""

from dataclasses import dataclass as python_dataclass
from pathlib import Path
from typing import ClassVar

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.utils import struct
from neuralqx.utils.errors import FrozenStructError
from neuralqx.utils.errors import ValidationError
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field
from neuralqx.utils.struct import io


class FieldRecord(Struct):
    species: ClassVar[str] = "matter"
    weights: object
    scale: float = field(
        static=True,
        converter=float,
        validator=[lambda v: v > 0, lambda obj, v: v < 10],
        default=2,
    )
    token: object = field(pytree=False, default_factory=list, repr=False, compare=False)
    width: int = field(static=True, init=False, derived=lambda r: r.weights.shape[-1])
    offset: int = field(init=False, default=3)


def test_pytree_paths_gradients_batching_and_compilation_identity():
    x = jnp.array([[1.0, -2.0, 3.0], [0.0, 4.0, 5.0]])
    record = FieldRecord(x)
    paths, _ = jax.tree_util.tree_flatten_with_path(record)
    assert [jax.tree_util.keystr(k) for k, v in paths] == [".weights", ".offset"]
    assert (
        struct.node_fields(FieldRecord) == ("weights", "offset")
        and record.tree_size() == 2
    )
    assert struct.static_fields(FieldRecord) == (
        "scale",
        "width",
    ) and struct.opaque_fields(FieldRecord) == ("token",)
    assert struct.derived_fields(FieldRecord) == ("width",)
    assert list(struct.fields(FieldRecord)) == [
        "weights",
        "scale",
        "token",
        "width",
        "offset",
    ]
    np.testing.assert_array_equal(
        jax.jit(
            jax.grad(
                lambda w: jnp.sum(record.replace(weights=w).weights ** 2) * record.scale
            )
        )(x),
        4 * x,
    )
    np.testing.assert_array_equal(
        jax.vmap(lambda w: record.replace(weights=w).weights.sum())(x), [2, 9]
    )
    traces = []

    @jax.jit
    def energy(r):
        traces.append(r.scale)
        return r.scale * jnp.sum(r.weights**2) + r.offset

    assert energy(record) == 113
    assert energy(record.replace(weights=-x)) == 113 and len(traces) == 1
    assert energy(record.replace(scale=3, offset=1)) == 166 and len(traces) == 2
    assert tuple(record)[1:] == (2.0, record.token, 3, 3)
    assert "token=" not in repr(record) and "weights=" in repr(record)
    assert (
        record != object()
        and record == record.replace(token=object())
        and record != record.replace(weights=-x)
    )
    with pytest.raises(FrozenStructError):
        record.scale = 4
    with pytest.raises(FrozenStructError):
        del record.token
    for changes in (dict(width=4), dict(missing=2)):
        with pytest.raises(TypeError):
            record.replace(**changes)
    for scale in [-1, 11]:
        with pytest.raises(ValidationError):
            record.replace(scale=scale)
    assert record.scale == 2 and record.offset == 3 and record.width == 3


def test_host_derived_field_can_be_unused_while_jax_traces_nodes():
    class Modes(Struct):
        values: object
        positive_count: int = field(
            pytree=False, init=False, derived=lambda obj: int(jnp.sum(obj.values > 0))
        )

    m = Modes(jnp.array([-2.0, 1.0, 3.0]))
    assert m.positive_count == 2
    np.testing.assert_array_equal(jax.jit(lambda r: r.values[::-1])(m), [3, 1, -2])
    identity = jax.jit(lambda r: r)(m)
    assert (
        identity.positive_count == 2
        and identity.replace(values=-m.values).positive_count == 1
    )
    with pytest.raises(jax.errors.ConcretizationTypeError):
        jax.jit(lambda r: r.positive_count)(m)


def test_field_views_and_derived_values_recompute_after_restore_and_replace():
    class Counters(Struct):
        history: object
        label: object = field(static=True, default="count")
        total: int = field(
            pytree=False, init=False, derived=lambda obj: sum(obj.history)
        )

    values = [2, 4]
    c = Counters(values)
    assert c.to_dict()["history"] is values and c.total == 6
    values.append(1)
    assert c.rederive() is c and c.total == 7
    assert c.to_dict(recursive=True, include_opaque=False) == {
        "history": [2, 4, 1],
        "label": "count",
    }
    assert io.to_python(
        {
            "value": (c, [np.int16(2), Path("result")]),
            "group": {1, 2},
            "fixed": frozenset({1}),
        }
    ) == {
        "value": ({"history": [2, 4, 1], "label": "count", "total": 7}, [2, "result"]),
        "group": {1, 2},
        "fixed": frozenset({1}),
    }
    with pytest.raises(TypeError):
        Counters.fields()["label"] = None
    with pytest.raises(TypeError):
        Counters.fields()["history"].make_default()
    for static in ([1], {"k": np.array(2)}, (jnp.arange(2),)):
        with pytest.raises(ValidationError):
            Counters([], static)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(static=True, pytree=False),
        dict(default=1, default_factory=list),
        dict(derived=lambda: 1),
        dict(derived=lambda: 1, init=False),
        dict(derived=lambda: 1, init=False, static=True, default=1),
        dict(derived=lambda: 1, init=False, pytree=False, serialize=True),
    ],
)
def test_contradictory_field_definitions_are_rejected(kwargs):
    with pytest.raises((TypeError, ValueError)):
        field(**kwargs)


def test_subclass_constructor_keeps_inherited_and_new_fields():
    class Operator(Struct):
        basis: str = field(static=True)

    class Rows(Operator):
        matrix: object
        hermitian: bool = field(static=True, default=False)

    matrix = jnp.eye(2)
    rows = Rows("spin", matrix, hermitian=True)
    assert rows.basis == "spin" and rows.matrix is matrix and rows.hermitian
    assert not Rows("spin", matrix).hermitian
    assert struct.node_fields(Rows) == ("matrix",)
    assert struct.static_fields(Rows) == ("basis", "hermitian")


def test_inherited_and_keyword_only_constructors_keep_validation_order():
    calls = []

    class Parent(Struct):
        first: int
        optional: int = 2

    class Child(Parent):
        multiplier: int = field(
            kw_only=True, converter=lambda obj, v: obj.first * int(v)
        )

        def __post_init__(self):
            calls.append(self.multiplier)

    c = Child(2, multiplier="3")
    assert tuple(c) == (2, 2, 6) and calls == [6]
    for args, kwargs in [((2, 3, 4), {}), ((2,), {}), ((), {"multiplier": 2})]:
        with pytest.raises(TypeError):
            Child(*args, **kwargs)
    with pytest.raises(ValidationError):

        class Misordered(Parent):
            required: int

    @struct.dataclass(name="Record")
    class Annotated:
        a: int
        b: int = 1

        def plus(self):
            return self.a + self.b

    assert isinstance(Annotated(2), Struct) and Annotated(2).plus() == 3
    assert struct.register_class(Annotated) is Annotated


@pytest.mark.parametrize(
    "other,expected",
    [
        ({"n": [np.ones(2)]}, True),
        ({"n": [np.zeros(2)]}, False),
        ({}, False),
        ({"m": [np.ones(2)]}, False),
    ],
)
def test_record_equality_on_nested_pytree_arrays(other, expected):
    class Nested(Struct):
        params: object

    assert (Nested({"n": [np.ones(2)]}) == Nested(other)) is expected


def test_registered_container_preserves_auxiliary_data_and_uses_its_codec(tmp_path):
    @python_dataclass
    class Quantity:
        v: object
        unit: str

    struct.register_attrs_type(
        Quantity,
        node_fields=["v"],
        static_fields=["unit"],
        constructor=lambda v: Quantity(**v),
        serializer=lambda q: {"physical": q.v, "unit": q.unit},
        deserializer=lambda p: Quantity(p["physical"], p["unit"]),
    )
    q = Quantity(jnp.array([2.0, 3.0]), "J")
    assert struct.is_registered_pytree_type(Quantity)
    q2 = jax.tree.map(lambda x: 2 * x, q)
    assert q2.unit == "J"
    np.testing.assert_array_equal(q2.v, [4, 6])
    saved = io.load(io.export(q, tmp_path / "q.zip"))
    np.testing.assert_array_equal(saved.v, q.v)
    assert saved.unit == q.unit
    assert io.to_python(q)["unit"] == "J"


@pytest.mark.parametrize(
    "dtype", [np.bool_, np.int32, np.float32, np.complex64, np.complex128]
)
def test_numpy_scalar_checkpoints_are_json_writable_and_exact(tmp_path, dtype):
    v = dtype(1 + 0.125j if np.issubdtype(dtype, np.complexfloating) else 1)
    assert io.load(io.export({"scalar": v}, tmp_path / "scalar.zip")) == {
        "scalar": v.item()
    }


@pytest.mark.parametrize(
    "valid",
    [
        lambda x: np.all(x > 0),
        lambda x: jnp.all(x > 0),
        lambda x: np.asarray(np.all(x > 0)),
        lambda x: bool(np.all(x > 0)),
    ],
)
def test_host_validators_respect_boolean_results_from_scientific_arrays(valid):
    class Positive(Struct):
        density: object = field(validator=valid)

    good = Positive(np.array([2.0, 4.0]))
    with pytest.raises(ValidationError):
        good.replace(density=np.array([-2.0, 4.0]))
    np.testing.assert_array_equal(good.density, [2.0, 4.0])


def test_differentiating_a_validated_structure_preserves_the_gradient():
    class Positive(Struct):
        a: object = field(validator=lambda v: jnp.all(v > 0))

    x = jnp.array([2.0, 3.0])
    np.testing.assert_array_equal(
        jax.jit(jax.grad(lambda v: jnp.sum(Positive(v).a ** 2)))(x), [4.0, 6.0]
    )
