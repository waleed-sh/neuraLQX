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


"""Check explicit and initialized variable collections on each tensor owner."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.reference import basis
from tests.samplers.reference import levels
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution

from .expectations import assert_owned


def check_callable(full, explicit, projected):
    n = jax.device_count()
    x = basis(4)
    k = np.arange(16, dtype=np.float32).reshape(4, 4) / 73
    h = np.array([0.3, -0.6, 0.2, 0.17], np.float32)
    p = {"kernel": jnp.asarray(k), "head": jnp.asarray(h)}

    def apply(arg, x):
        weights = arg["params"] if full else arg
        scale = arg["scales"]["scale"] if full else 0.75
        return scale * jnp.tanh(x @ weights["kernel"]) @ weights["head"]

    def init(key, shape, dtype):
        return {"params": p, "scales": {"scale": jnp.asarray(0.75, jnp.float32)}}

    if projected:
        apply = nn.projectors.NonVacuum()(apply)
    model = nn.TensorParallel(
        apply,
        {"kernel": P(None, "tensor"), "head": P("tensor")},
        init_fn=init,
        expects_variables=full,
    )
    with execution(operators=True, tensor=2):
        vs = VariationalState(
            MetropolisLocal(levels(2, 4), n_chains=n),
            model,
            variables=init(None, None, None) if explicit else None,
            n_samples=2 * n,
            seed=13,
        )
        for tag, array in p.items():
            check_slices(vs.parameters[tag], array, partitions=2)
        state = vs.model_state["base"] if projected else vs.model_state
        assert state["scales"]["scale"].sharding.is_fully_replicated
        if projected:
            assert all(
                v.sharding.is_fully_replicated
                for v in jax.tree.leaves(vs.model_state["projector"])
            )
        ref = np.exp(0.75 * np.tanh(x @ k) @ h)
        if projected:
            ref[0] = 0
        assert_owned(
            jnp.exp(vs.log_value(place_sample_batch(jnp.asarray(x)))), ref, atol=6e-7
        )
