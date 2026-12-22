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


"""Framework extraction and transfers retain the destination model's semantics."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen
from flax import nnx
from flax.core import FrozenDict

import jax
from neuralqx import nn
from neuralqx.utils.frameworks import FrameworkApply
from neuralqx.utils.frameworks import FrameworkMerge
from neuralqx.utils.frameworks import as_framework
from neuralqx.utils.frameworks.transfer import model_parameters
from neuralqx.utils.frameworks.transfer import transfer_parameter_tree
from neuralqx.utils.io.serialization.registry import decode_config
from neuralqx.utils.io.serialization.registry import encode_config
from tests.nn.reference import basis
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters


@pytest.mark.jaxjit
def test_equivalent_model_definitions_reuse_traces_without_capturing_weights():
    class Wave(nnx.Module):
        def __init__(self, value):
            self.scale = nnx.Param(jnp.asarray(value))

        def __call__(self, x):
            return self.scale[...] * x.sum(-1)

    @jax.jit(static_argnums=(0, 1))
    def evaluate(apply, merge, weights, buffers, x):
        return apply(merge(weights, buffers), x)

    def arguments(value):
        fw, variables = as_framework(Wave(value))
        return FrameworkApply(fw), FrameworkMerge(fw), *fw.split_variables(variables)

    x = jnp.ones((3, 5))
    np.testing.assert_array_equal(evaluate(*arguments(2.0), x), 10)
    other = arguments(3.0)
    with jax.no_tracing():
        result = evaluate(*other, x)
    np.testing.assert_array_equal(result, 15)


@pytest.mark.jaxjit
def test_identical_repr_and_hash_do_not_alias_distinct_static_models():
    class Wave(linen.Module):
        factor: int

        def __repr__(self):
            return "Wave()"

        def __hash__(self):
            return 7

        def __call__(self, x):
            return self.factor * x.sum(-1)

    @jax.jit(static_argnums=0)
    def evaluate(apply, x):
        return apply({"params": {}}, x)

    x = jnp.ones((3, 5))
    first, other = (FrameworkApply(as_framework(Wave(k))[0]) for k in (2, 3))
    assert hash(first) == hash(other) and first != other
    np.testing.assert_array_equal(evaluate(first, x), 10)
    np.testing.assert_array_equal(evaluate(other, x), 15)


def test_calling_convention_is_part_of_the_static_framework_key():
    def apply(data, x):
        return data.get("offset", 0) + x

    direct, wrapped = (
        FrameworkApply(as_framework(apply, expects_variables=flag)[0])
        for flag in (False, True)
    )
    assert direct != wrapped
    variables = {"params": {"offset": 3}}
    assert direct(variables, 5) == 8
    assert wrapped(variables, 5) == 5


@pytest.mark.parametrize("kind", ["mlp", "rbm", "jastrow", "cnn", "gnn", "rnn"])
def test_all_shipped_model_recipes_restore_the_same_wavefunction_after_weight_transfer(
    kind,
):
    source = make_model(kind)
    recipe = encode_config(source)
    model = decode_config(recipe)
    assert type(model) is type(source)
    graph, initial, state = nnx.split(model, nnx.Param, ...)
    weights = transfer_parameter_tree(model_parameters(source), initial)
    buffers = transfer_parameter_tree(nnx.split(source, nnx.Param, ...)[2], state)
    restored = nnx.merge(graph, weights, buffers)
    assert encode_config(restored) == recipe
    x = basis(4).astype(np.int32)
    expected = evaluate(kind, parameters(source), x)
    np.testing.assert_allclose(restored(jnp.asarray(x)), expected, rtol=3e-5, atol=5e-6)


def test_linen_recipe_and_bound_parameter_extraction_reproduce_model():
    module = nn.to_linen(nn.MLP, 3, (4,), activation="tanh")
    clone = decode_config(encode_config(module))
    x = jnp.array([[1.0, 0.0, 1.0], [-1.0, 0.0, -1.0]])
    variables = module.init(jax.random.key(42), x)
    donor = model_parameters(module.bind(variables))
    np.testing.assert_allclose(
        clone.apply({"params": donor}, x), module.apply(variables, x)
    )
    assert model_parameters(module, variables=variables) is variables["params"]
    assert model_parameters(module, parameters=donor) is donor
    with pytest.raises(ValueError):
        model_parameters(module)
    with pytest.raises(ValueError):
        model_parameters(module, parameters=donor, variables=variables)


def test_compatible_transfer_keeps_destination_containers_dtypes_and_scalar_promotion():
    values = np.arange(4, dtype=np.float32)
    src = {"w": values, "scalar": jnp.array(2, dtype=jnp.asarray(12).dtype)}
    target = FrozenDict({"w": jnp.zeros(4, dtype=jnp.float32), "scalar": jnp.array(12)})
    out = transfer_parameter_tree(src, target)
    values.fill(-11)
    assert isinstance(out, FrozenDict)
    np.testing.assert_array_equal(out["w"], [0, 1, 2, 3])
    assert out["scalar"].weak_type and not src["scalar"].weak_type
    np.testing.assert_array_equal(target["w"], np.zeros(4))
    np.testing.assert_array_equal(transfer_parameter_tree(np.int16(7), np.int16(0)), 7)


@pytest.mark.parametrize(
    "source,target,phrase",
    [
        ({"a": 1}, {"b": 1}, "Missing"),
        ([1], (1,), "structures"),
        (np.ones((2, 3), np.float32), np.ones((3, 2), np.float32), "shape"),
        (np.ones(2, np.int32), np.ones(2, np.float32), "dtype"),
        (jax.ShapeDtypeStruct((2,), jnp.float32), jnp.ones(2, jnp.float32), "concrete"),
    ],
)
def test_rejected_transfers_identify_incompatible_layout(source, target, phrase):
    with pytest.raises((TypeError, ValueError), match=phrase):
        transfer_parameter_tree(source, target)


def test_transfer_rejects_tracers_and_precision_loss_before_placement():
    with pytest.raises(TypeError, match="concrete"):
        jax.jit(lambda a: transfer_parameter_tree(a, jnp.zeros_like(a)))(jnp.array(2))
    with jax.enable_x64(False):
        with pytest.raises(ValueError, match="precision"):
            transfer_parameter_tree(np.ones(1, np.float64), np.zeros(1, np.float64))


@pytest.mark.parametrize("flavor", ["nnx", "linen", "callable", "variables"])
def test_framework_forward_and_connected_outputs_follow_same_state_and_training_kwargs(
    flavor,
):
    class WaveNNX(nnx.Module):
        def __init__(self):
            self.scale = nnx.Param(jnp.asarray(2.0))

        def __call__(self, x, shift=0):
            return self.scale[...] * x.sum(-1) + shift

    class WaveLinen(linen.Module):
        @linen.compact
        def __call__(self, x, shift=0):
            s = self.param("scale", lambda _: jnp.asarray(2.0))
            return s * x.sum(-1) + shift

    def apply(v, x, shift=0):
        return (v["params"] if flavor == "variables" else v)["scale"] * x.sum(
            -1
        ) + shift

    def init(key, shape, dtype):
        return {"params": {"scale": jnp.array(2.0)}, "counter": 3}

    model = {"linen": WaveLinen(), "nnx": WaveNNX()}.get(flavor, apply)
    fw, v = as_framework(model, init_fn=init, expects_variables=flavor == "variables")
    assert as_framework(fw)[0] is fw and isinstance(hash(fw), int)
    if flavor == "nnx":
        with pytest.raises(RuntimeError):
            fw.init(jax.random.key(1), (1, 3), dtype=jnp.float32)
        assert jax.tree.structure(
            model_parameters(model, variables=v)
        ) == jax.tree.structure(model_parameters(model))
    else:
        v = fw.init(jax.random.key(1), (1, 3), dtype=jnp.float32)
    x = jnp.array([[1.0, 2.0, 3.0], [1.0, 0.0, -1.0]])
    t = jnp.array([[2.0, 2.0, -3.0], [3.0, 5.0, 1.0]])
    training = {"shift": 0.5}
    np.testing.assert_allclose(
        fw.apply_variables(v, x, training_kwargs=training), [12.5, 0.5]
    )
    np.testing.assert_allclose(
        fw.apply_connected(
            v, x, t, jnp.array([1, 0]), training_kwargs=training, chunk_size=1
        ),
        [2.5, 18.5],
    )
    assert fw.jit_cache_key() == fw.jit_cache_key()
    if flavor in ("linen", "nnx"):
        for bad in (2, {}):
            with pytest.raises((TypeError, ValueError)):
                fw.split_variables(bad)
    if flavor == "linen":
        arr, mutable = fw.apply_variables(v, x, mutable=["stats"])
        np.testing.assert_allclose(arr, [12, 0])
        assert isinstance(mutable, dict)
    if flavor in ("callable", "variables"):
        with pytest.raises(NotImplementedError):
            fw.apply_variables(v, x, mutable=["state"])
        assert fw.split_variables({"w": 1}) == ({"w": 1}, {})
        assert fw.model_state_from_variables(v) == {"counter": 3}


def test_factory_rejects_ambiguous_or_uninitialized_models():
    def f(p, x):
        return x

    for args, kwargs in [((f,), {"apply_fn": f}), ((), {}), ((object(),), {})]:
        with pytest.raises((TypeError, ValueError)):
            as_framework(*args, **kwargs)
    with pytest.raises(RuntimeError):
        as_framework(f)[0].init(jax.random.key(1), (1, 2), dtype=jnp.int32)


@pytest.mark.parametrize("projection", ["nonvacuum", "even", "phase"])
@pytest.mark.parametrize("whole_variables", [False, True])
def test_projected_callable_separates_weights_and_applies_dense_projector_to_connections(
    projection, whole_variables
):
    from tests.nn.projections import projection_matrix
    from tests.nn.projections import projector_for

    x = basis(3).astype(np.int32)
    weights = jnp.array([0.15, -0.20, 0.09], dtype=jnp.float32)

    def initialize(key, shape, dtype):
        return {"params": {"w": weights}, "counts": jnp.int32(3)}

    def amplitude(v, x, shift=0.0):
        return x @ (v["params"] if whole_variables else v)["w"] + shift

    projector = projector_for(projection, 3)
    fw, _ = as_framework(
        projector(amplitude), init_fn=initialize, expects_variables=whole_variables
    )
    variables = fw.init(jax.random.key(4), (2, 3), dtype=jnp.int32)
    base = variables["base"]
    assert fw.has_projector and isinstance(hash(fw), int)
    for container in (base, variables):
        params, state = fw.split_variables(container)
        rebuilt = fw.merge_variables(params, state)
        assert np.asarray(state["base"]["counts"]) == 3
        assert jax.tree.structure(rebuilt) == jax.tree.structure(variables)
        np.testing.assert_array_equal(params["w"], weights)
    default = fw.merge_variables({"w": weights})
    np.testing.assert_array_equal(fw.parameters_from_variables(default)["w"], weights)
    options = {"shift": 0.12}
    dense = projection_matrix(x, projection) @ np.exp(x @ np.asarray(weights) + 0.12)
    logs = fw.apply_variables(variables, jnp.asarray(x), training_kwargs=options)
    np.testing.assert_allclose(np.exp(logs), dense, atol=2e-6, rtol=3e-6)
    indices = np.array([5, 2, 0, 6])
    values = fw.apply_connected(
        variables,
        jnp.asarray(x),
        jnp.asarray(x[indices]),
        jnp.asarray([0, 5, 4, 0]),
        training_kwargs=options,
        chunk_size=2,
    )
    np.testing.assert_allclose(np.exp(values), dense[indices], atol=2e-6, rtol=3e-6)
    with pytest.raises(NotImplementedError):
        fw.apply_variables(variables, x, mutable=["counts"])


def test_empty_graph_constructor_recipe_restores_isolated_vertices():
    graph_model = nn.GNN(3, np.empty((0, 2), dtype=np.int32), width=2, depth=1, rngs=5)
    recipe = encode_config(graph_model)
    target = decode_config(recipe)
    definition, _, _ = nnx.split(target, nnx.Param, ...)
    _, weights, buffers = nnx.split(graph_model, nnx.Param, ...)
    restored = nnx.merge(definition, weights, buffers)
    assert encode_config(restored) == recipe
    x = jnp.array([[1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]])
    np.testing.assert_allclose(restored(x), graph_model(x))
