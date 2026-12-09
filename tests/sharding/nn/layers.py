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


"""Verify both the pieces owned by each device and the global linearization."""

import numpy as np
from flax import nnx

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.nn.layer_reference import layer_case
from tests.nn.reference import directions
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.sharding.layouts import check_slices

# Each entry names the dimension distributed over the tensor group.
DIMENSIONS = {
    "linear": {"kernel": 1, "bias": 0},
    "conv": {"kernel": 2, "bias": 0},
    "embed": {"embedding": 1},
    "layer_norm": {"scale": 0, "bias": 0},
    "rms_norm": {"scale": 0},
    "graph": {
        "self_map/kernel": 1,
        "neighbor_map/kernel": 1,
        "self_map/bias": 0,
        "neighbor_map/bias": 0,
    },
    "sequential": {
        "layers/0/kernel": 1,
        "layers/0/bias": 0,
        "layers/2/kernel": 0,
        "layers/2/bias": None,
    },
}


def arrays_by_name(tree):
    return {
        "/".join(str(key.key) for key in path): v
        for path, v in jax.tree_util.tree_flatten_with_path(tree)[0]
    }


def check_layer(kind, *, override=None):
    mesh = tensor_mesh()
    axis = mesh.axis_names[-1]
    count = mesh.shape[axis]
    eager, args, reference = layer_case(kind, features=max(4, count))
    host = parameters(eager)
    # Pass a pure factory so no existing arrays can masquerade as partitioned initialization.
    actual = nn.init_tensor_parallel(
        lambda: layer_case(kind, features=max(4, count))[0], parameter_rules=override
    )
    plan = nn.tensor_parallel_plan(actual)
    inputs = arrays_by_name(host)
    graph, p, state = nnx.split(actual, nnx.Param, ...)
    tensors = arrays_by_name(nnx.to_pure_dict(p))
    expected_dims = dict(DIMENSIONS[kind])
    for name, spec in (override or {}).items():
        expected_dims[name] = next((i for i, a in enumerate(spec) if a), None)
    assert set(tensors) == set(inputs)
    expected_count = 0
    for part in plan.parameters:
        dim = expected_dims[part.path]
        value = tensors[part.path]
        if dim is not None:
            expected_count += inputs[part.path].size
        spec = (
            P()
            if dim is None
            else P(*(axis if i == dim else None for i in range(value.ndim)))
        )
        assert value.sharding.is_equivalent_to(NamedSharding(mesh, spec), value.ndim)
        check_slices(
            value,
            inputs[part.path],
            partitions=count if dim is not None else 1,
            atol=5e-7,
        )
    assert plan.sharded_parameter_count == expected_count
    # Distinct contents for each sample owner expose accidental local reductions.
    batch = np.concatenate(
        [
            args[0] + (0 if kind == "embed" else i * 0.2)
            for i in range(mesh.shape[mesh.axis_names[0]])
        ]
    )
    args = (batch, *args[1:])

    def place(a, spec):
        return jax.make_array_from_callback(
            a.shape, NamedSharding(mesh, spec), lambda idx: a[idx]
        )

    sample = jax.jit(lambda x: x)(place(batch, P(mesh.axis_names[0])))
    extras = tuple(place(a, P()) for a in args[1:])

    def call(params, x):
        return nnx.merge(graph, params, state)(x, *extras)

    d = directions(host, seed=218)
    # Keep the direction on the same owners as each parameter for real multi-host JVP.
    dp = jax.tree.map(lambda x: x, p)
    nnx.replace_by_pure_dict(
        dp, jax.tree.map(lambda x, u: place(u, x.sharding.spec), nnx.to_pure_dict(p), d)
    )
    with jax.set_mesh(mesh):
        y, dy = jax.jit(lambda p, dp, x: jax.jvp(lambda w: call(w, x), (p,), (dp,)))(
            p, dp, sample
        )
    expected = reference(host, *args)
    deriv = (
        reference(shifted(host, d, 0.0001), *args)
        - reference(shifted(host, d, -0.0001), *args)
    ) / 0.0002
    from .expectations import assert_owned

    assert_owned(y, expected, atol=8e-6)
    assert_owned(dy, deriv, atol=7e-5, rtol=3e-4)
