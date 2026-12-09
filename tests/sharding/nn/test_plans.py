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


"""Public partition planning, custom rules and shape-only initialization."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.nn.parallel.plan import place_parameter
from neuralqx.nn.parallel.plan import plan_parameters
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution

pytestmark = pytest.mark.multidevice


@pytest.mark.parametrize(
    "shape,expected",
    [
        ((3, 6), P(None, "tensor")),
        ((4, 1), P("tensor", None)),
        ((4, 3, 1), P("tensor", None, None)),
        ((3, 5), P()),
        ((7,), P()),
        ((), P()),
    ],
)
def test_generic_fallback_places_only_evenly_divisible_dimensions(shape, expected):
    with execution(tensor=2):
        p = {"weight": jnp.ones(shape), "other": jnp.arange(8.0).reshape(2, 4)}
        plan = plan_parameters(p, generic=True)
        assert plan.specs["weight"] == expected
        placed = plan.place(p)
        for tag in p:
            check_slices(
                placed[tag], p[tag], partitions=2 if any(plan.specs[tag]) else 1
            )
        for in_mesh in [False, True]:
            with (
                jax.set_mesh(tensor_mesh())
                if in_mesh
                else jax.set_mesh(jax.sharding.get_mesh())
            ):
                y = jax.jit(lambda w: plan.constrain(w)["weight"] * 2)(placed)
                np.testing.assert_array_equal(y, 2 * np.asarray(p["weight"]))


@pytest.mark.parametrize(
    "rules,msg",
    [
        ({"missing/*": P()}, "matches no parameter"),
        ({"kernel": ("tensor",)}, "PartitionSpec"),
        ({"kernel": P("tensor", "tensor")}, "Invalid"),
        ({"kernel": P(None, None, None)}, "Invalid"),
        ({"kernel": P("unknown")}, "does not divide"),
        ({"bias": P("tensor")}, "does not divide"),
    ],
)
def test_invalid_user_partition_fails_with_the_parameter_or_rule(rules, msg):
    with execution(tensor=2):
        with pytest.raises(ValueError, match=msg):
            nn.tensor_parallel_plan(
                nn.layers.Linear(4, 3, rngs=7), parameter_rules=rules
            )


def test_shape_only_and_already_placed_values_preserve_dtype_weakness_and_identity():
    with execution(tensor=2):
        sh = NamedSharding(tensor_mesh(), P("tensor"))
        value = jax.ShapeDtypeStruct((8,), jnp.float32, weak_type=True)
        meta = place_parameter(value, sh)
        assert (
            meta.shape == value.shape
            and meta.dtype == value.dtype
            and meta.weak_type
            and meta.sharding == sh
        )
        placed = place_parameter(jnp.arange(8), sh)
        assert place_parameter(placed, sh) is placed
        with pytest.raises(ValueError, match="No parameter"):
            nn.tensor_parallel_plan(nn.layers.Activation())
        with pytest.raises(TypeError):
            nn.tensor_parallel_plan(object())
        with pytest.raises(TypeError):
            nn.register_tensor_parallel_rule(object)


def test_registered_rule_inheritance_and_user_precedence(monkeypatch):
    from neuralqx.nn.parallel import rules

    monkeypatch.setattr(rules, "_RULES", dict(rules._RULES))

    class Weights(nnx.Module):
        def __init__(self):
            self.w = nnx.Param(jnp.arange(24.0).reshape(4, 6))

    class Child(Weights):
        pass

    def rows(m, a, n):
        return {("w",): P(a, None)}

    def cols(m, a, n):
        return {("w",): P(None, a)}

    nn.register_tensor_parallel_rule(Weights)(rows)
    with pytest.raises(ValueError, match="already exists"):
        nn.register_tensor_parallel_rule(Weights)(cols)
    with execution(tensor=2):
        assert nn.tensor_parallel_plan(Child()).parameters[0].spec == P("tensor", None)
        nn.register_tensor_parallel_rule(Weights, replace=True)(cols)
        assert nn.tensor_parallel_plan(Child()).parameters[0].spec == P(None, "tensor")
        assert nn.tensor_parallel_plan(
            Child(), parameter_rules={"w": P("tensor", None)}
        ).parameters[0].spec == P("tensor", None)
    calls = []
    with execution(tensor=1):
        m = nn.init_tensor_parallel(lambda: calls.append(1) or Child())
        assert (
            calls == [1]
            and m.w[...].is_fully_addressable
            and len(m.w[...].devices()) == 1
        )


@pytest.mark.parametrize("override", [False, True])
def test_tied_affine_weights_respect_native_axis_metadata_and_accumulate_both_gradients(
    override,
):
    class Tied(nnx.Module):
        def __init__(self):
            self.first = nn.layers.Linear(
                4, 4, kernel_axes=("tensor", None), bias_axes=(), rngs=31
            )
            self.second = self.first

        def __call__(self, x):
            return self.second(jnp.tanh(self.first(x)))

    x = np.arange(20, dtype=np.float32).reshape(5, 4) / 12 - 0.8
    upstream = np.linspace(-0.6, 0.9, x.size, dtype=np.float32).reshape(x.shape)
    rules = {"*/kernel": P(None, "tensor"), "*/bias": P("tensor")} if override else None
    with execution(operators=True, tensor=2):
        with nnx.use_eager_sharding(False):
            original = Tied()
        k, b = map(np.asarray, (original.first.kernel[...], original.first.bias[...]))
        model = nn.init_tensor_parallel(Tied, parameter_rules=rules)
        assert model.first is model.second
        layout = nn.tensor_parallel_plan(model)
        assert len(layout.parameters) == 2
        assert layout.sharded_parameter_count == k.size + (b.size if override else 0)
        tensor = tensor_mesh()
        expected = P(None, "tensor") if override else P("tensor", None)
        assert model.first.kernel[...].sharding.is_equivalent_to(
            NamedSharding(tensor, expected), 2
        )
        graph, p, other = nnx.split(model, nnx.Param, ...)

        def objective(q):
            y = nnx.merge(graph, q, other)(x)
            return (upstream * y).sum()

        grad = jax.jit(jax.grad(objective))(p)
        hidden = np.tanh(x @ k + b)
        back = (upstream @ k.T) * (1 - hidden**2)
        expected_grads = {
            "kernel": hidden.T @ upstream + x.T @ back,
            "bias": (upstream + back).sum(0),
        }
        group = next(iter(nnx.to_pure_dict(grad).values()))
        for key, value in group.items():
            np.testing.assert_allclose(value, expected_grads[key], atol=2e-6, rtol=3e-5)
