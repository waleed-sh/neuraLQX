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


"""Static adapters and their apply/merge wrappers must agree on model identity."""

from copy import deepcopy

import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen
from flax import nnx
from flax.core import FrozenDict

import jax
from neuralqx.nn.projectors import NonVacuum
from neuralqx.utils.frameworks import CallableFramework
from neuralqx.utils.frameworks import FlaxLinenFramework
from neuralqx.utils.frameworks import FlaxNNXFramework
from neuralqx.utils.frameworks import FrameworkApply
from neuralqx.utils.frameworks import FrameworkMerge
from neuralqx.utils.frameworks.projected import ProjectedFramework
from neuralqx.utils.frameworks.tensor_parallel import TensorParallelFramework
from neuralqx.utils.struct import field


def _check_identity(left, right, *, equal):
    for a, b in (
        (left, right),
        (left.jit_cache_key(), right.jit_cache_key()),
        (FrameworkApply(left), FrameworkApply(right)),
        (FrameworkMerge(left), FrameworkMerge(right)),
    ):
        assert (a == b) is equal
        assert (b == a) is equal
        assert len({a, b}) == (1 if equal else 2)


@pytest.mark.jaxjit
def test_callable_identity_protects_functions_and_calling_conventions():
    class Apply:
        def __init__(self, shift):
            self.shift = shift

        def __eq__(self, other):
            raise AssertionError("User callback equality must never run")

        def __call__(self, data, x):
            return x + self.shift + data.get("offset", 0)

    apply, init = Apply(1), Apply(2)
    base = CallableFramework(apply, init_fn=init)
    assert base != object()
    _check_identity(base, CallableFramework(apply, init_fn=init), equal=True)
    other = base.replace(apply_fn=Apply(5))
    wrapped = base.replace(expects_variables=True)
    for variant in (
        other,
        wrapped,
        base.replace(init_fn=Apply(2)),
        base.replace(framework_name="v2"),
    ):
        _check_identity(base, variant, equal=False)

    @jax.jit(static_argnums=0)
    def evaluate(framework, x):
        return framework.apply_variables({"params": {"offset": 3}}, x)

    assert [int(evaluate(fw, 0)) for fw in (base, other, wrapped, base)] == [4, 8, 1, 4]


@pytest.mark.jaxjit
def test_linen_hash_collision_compares_complete_definition_under_direct_jit():
    class Wave(linen.Module):
        factor: int

        def __hash__(self):
            return 7

        def __call__(self, x):
            return self.factor * x.sum(-1)

    @jax.jit(static_argnums=0)
    def evaluate(framework, x):
        return framework.apply_variables({"params": {}}, x)

    first, other, clone = (FlaxLinenFramework(Wave(k)) for k in (2, 3, 2))
    assert hash(first) == hash(other)
    _check_identity(first, other, equal=False)
    _check_identity(first, clone, equal=True)
    x = jnp.ones((2, 5))
    np.testing.assert_array_equal(evaluate(first, x), 10)
    np.testing.assert_array_equal(evaluate(other, x), 15)
    with jax.no_tracing():
        cached = evaluate(clone, x)
    np.testing.assert_array_equal(cached, 10)


def test_linen_array_fields_are_never_formatted_or_compared():
    class Wave(linen.Module):
        settings: FrozenDict

        def __repr__(self):
            raise AssertionError("Formatting array fields could copy device buffers")

    class CollidingWave(Wave):
        def __hash__(self):
            return 1

    for constructor in (Wave, CollidingWave):
        first, other = (constructor(FrozenDict({"data": (jnp.full(3, k),)})) for k in (1, 2))
        with jax.transfer_guard("disallow"):
            fw = FlaxLinenFramework(first)
            _check_identity(fw, FlaxLinenFramework(first), equal=True)
            _check_identity(fw, FlaxLinenFramework(other), equal=False)


def test_unhashable_linen_recipes_reuse_only_the_same_instance():
    class Wave(linen.Module):
        def __hash__(self):
            raise TypeError("This recipe does not define a value hash")

    model = Wave()
    framework = FlaxLinenFramework(model)
    _check_identity(framework, FlaxLinenFramework(model), equal=True)
    _check_identity(framework, FlaxLinenFramework(Wave()), equal=False)


def test_copied_frameworks_recompute_opaque_identity_and_cached_hashes():
    class Wave(linen.Module):
        offsets: jax.Array

    original = FlaxLinenFramework(Wave(jnp.zeros(2)))
    apply = FrameworkApply(original, (("training", False),))
    merge = FrameworkMerge(original)
    # Fill the caches before copying all three objects in one operation.
    hash(apply)
    hash(merge)
    copied, copied_apply, copied_merge = deepcopy((original, apply, merge))
    assert copied.model is not original.model
    _check_identity(original, copied, equal=False)
    for new, old, fresh in (
        (copied_apply, apply, FrameworkApply(copied, apply.training_kwargs)),
        (copied_merge, merge, FrameworkMerge(copied)),
    ):
        assert new != old
        assert new == fresh and hash(new) == hash(fresh)


@pytest.mark.jaxjit
def test_nnx_static_graph_reuses_traces_but_weights_remain_dynamic():
    class Wave(nnx.Module):
        def __init__(self, shift, weight):
            self.shift = shift
            self.weight = nnx.Param(jnp.asarray(weight))

        def __call__(self, x):
            return self.shift + self.weight[...] * x

    @jax.jit(static_argnums=0)
    def evaluate(framework, variables, x):
        return framework.apply_variables(variables, x)

    first, weights = FlaxNNXFramework.from_model(Wave(1, 2.0))
    clone, updated = FlaxNNXFramework.from_model(Wave(1, 3.0))
    other, values = FlaxNNXFramework.from_model(Wave(4, 3.0))
    _check_identity(first, clone, equal=True)
    for variant in (
        other,
        first.replace(projected_model=True),
        first.replace(supports_connections=True),
    ):
        _check_identity(first, variant, equal=False)
    x = jnp.ones(2)
    np.testing.assert_array_equal(evaluate(first, weights, x), 3)
    with jax.no_tracing():
        cached = evaluate(clone, updated, x)
    np.testing.assert_array_equal(cached, 4)
    np.testing.assert_array_equal(evaluate(other, values, x), 7)


def test_composed_frameworks_include_base_projector_and_partition_policy():
    def apply(params, x):
        return x.sum(-1)

    base = CallableFramework(apply)
    projector = NonVacuum(vacuum=jnp.zeros(2))
    alternative = NonVacuum(vacuum=jnp.ones(2))
    projected = ProjectedFramework(base, projector)
    tensor = TensorParallelFramework(projected, ())
    with jax.transfer_guard("disallow"):
        _check_identity(
            projected, ProjectedFramework(CallableFramework(apply), projector), equal=True
        )
        for alternate in (
            projected.replace(base=base.replace(expects_variables=True)),
            projected.replace(projector=alternative),
        ):
            _check_identity(projected, alternate, equal=False)
            _check_identity(tensor, tensor.replace(base=alternate), equal=False)
        _check_identity(tensor, tensor.replace(generic=True), equal=False)


def test_custom_callable_adapter_keeps_additional_static_and_dynamic_fields():
    class Extended(CallableFramework):
        shift: int = field(static=True, default=0)

    class WithBuffer(CallableFramework):
        buffer: jax.Array = field(default=None)

    def apply(params, x):
        return x

    base = Extended(apply)
    _check_identity(base, base.replace(shift=1), equal=False)
    buffered = WithBuffer(apply, buffer=jnp.zeros(3))
    other = buffered.replace(buffer=jnp.ones(3))
    with jax.transfer_guard("disallow"):
        _check_identity(buffered, other, equal=False)


def test_extended_adapters_keep_additional_static_fields():
    class Linen(FlaxLinenFramework):
        shift: int = field(static=True, default=0)

    class NNX(FlaxNNXFramework):
        shift: int = field(static=True, default=0)

    class Projected(ProjectedFramework):
        shift: int = field(static=True, default=0)

    class Parallel(TensorParallelFramework):
        shift: int = field(static=True, default=0)

    base = Linen(linen.Dense(2))
    nnx_base, _ = FlaxNNXFramework.from_model(nnx.Linear(2, 1, rngs=nnx.Rngs(0)))
    projected = Projected(base, NonVacuum(vacuum=jnp.zeros(2)))
    for adapter in (base, NNX(nnx_base.graphdef), projected, Parallel(base, ())):
        _check_identity(adapter, adapter.replace(shift=1), equal=False)
