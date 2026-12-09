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


"""Tensor parallelism through user callables, NNX, Linen and checkpoint entry points."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen

import jax
from neuralqx import nn
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.reference import basis
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.samplers.reference import levels
from tests.sharding.layouts import execution

from .expectations import assert_owned

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("full", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize("projected", [False, True])
def test_callable_initialization_and_collections_follow_the_selected_convention(
    full, explicit, projected
):
    from .frameworks import check_callable

    check_callable(full, explicit, projected)


class LinenModel(linen.Module):
    @linen.compact
    def __call__(self, x):
        y = linen.Dense(4, name="mix")(x.astype(jnp.float32))
        return linen.Dense(1, name="head")(jnp.tanh(y))[..., 0]


@pytest.mark.parametrize("facade", [True, False])
def test_native_linen_and_neuralqx_facade_keep_portable_variables_and_global_gradients(
    facade,
):
    n = jax.device_count()
    x = jnp.asarray(basis(4))
    h = levels(2, 4)
    model = nn.models.linen.MLP(4, (4,), activation="tanh") if facade else LinenModel()
    variables = model.init(jax.random.key(32), x)
    with execution(operators=True, tensor=2):
        s = VariationalState(
            MetropolisLocal(h, n_chains=n),
            model,
            variables=variables,
            n_samples=n * 2,
            seed=21,
        )
        assert any(
            not a.sharding.is_fully_replicated for a in jax.tree.leaves(s.parameters)
        )
        expected = model.apply(variables, x)
        assert_owned(s.log_value(x), expected)
        grad = jax.grad(lambda p: model.apply({"params": p}, x).real.sum())(
            variables["params"]
        )
        actual = jax.jit(
            jax.grad(
                lambda p: s.framework.apply_variables(
                    s.framework.merge_variables(p, s.model_state), x
                ).real.sum()
            )
        )(s.parameters)
        for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(grad), strict=True):
            assert_owned(a, b, atol=5e-6)


@pytest.mark.parametrize("projected", [False, True])
def test_checkpoint_retains_physical_amplitudes_and_replays_partitioned_chains(
    tmp_path, projected
):
    h = levels(2, 4)
    n = jax.device_count()
    x = jnp.asarray(basis(4))
    m = make_model("mlp")
    p = parameters(m)
    expected = np.exp(evaluate("mlp", p, x))
    if projected:
        m = nn.projectors.NonVacuum()(m)
        expected[0] = 0
    file = tmp_path / "network.nqx"
    with execution(samples=True, operators=True, tensor=2):
        s = VariationalState(
            MetropolisLocal(h, n_chains=n), m, n_samples=4 * n, seed=12
        )
        saved, _ = s.sample()
        s.save(file, include_samples=True)
        recovered = VariationalState.from_file(file)
        np.testing.assert_array_equal(recovered.samples, saved)
        assert_owned(jnp.exp(recovered.log_value(x)), expected)
        np.testing.assert_array_equal(recovered.sample()[0], s.sample()[0])
        assert any(
            not a.sharding.is_fully_replicated
            for a in jax.tree.leaves(recovered.parameters)
        )
    with execution(samples=False, operators=False, tensor=1):
        fresh = VariationalState.from_file(
            file, sampler_mode="restart", sampler_seed=31
        )
        assert_owned(jnp.exp(fresh.log_value(x)), expected)
        assert all(
            a.sharding.is_fully_replicated for a in jax.tree.leaves(fresh.parameters)
        )
