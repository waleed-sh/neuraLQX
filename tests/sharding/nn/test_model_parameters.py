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


"""Tensor layout of model parameters and constant state in each numerical precision."""

from fnmatch import fnmatchcase

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.nn.reference import MODELS
from tests.nn.reference import basis
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution

from .expectations import assert_owned
from .layers import arrays_by_name

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]

# The layout conventions are part of the shipped architecture descriptions.
# Dimensions counted from the end also describe higher-rank convolution kernels.
PARTITIONED = {
    "mlp": {"hidden/0/kernel": -1, "hidden/0/bias": 0, "hidden/1/kernel": 0},
    "rbm": {"hidden/kernel": -1, "hidden/bias": 0},
    "cnn": {
        "convolutions/0/kernel": -1,
        "convolutions/0/bias": 0,
        "convolutions/1/kernel": -2,
        "readout/kernel": 0,
        "head/kernel": 0,
    },
    "gnn": {
        "encoder/kernel": -1,
        "encoder/bias": 0,
        "node_embedding": -1,
        "messages/*/kernel": 0,
        "readout/kernel": 0,
        "head/kernel": 0,
    },
    "jastrow": {"coupling": 0, "linear": 0},
    "rnn": {
        "embedding/embedding": -1,
        "recurrent/kernel": 0,
        "phase/kernel": 0,
        "probability/kernel": 0,
    },
}


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("precision", ["single", "double", "mixed"])
def test_shape_first_sharded_models_preserve_precision_and_replicate_nontrainable_state(
    kind, precision
):
    if precision != "single" and not jax.config.x64_enabled:
        pytest.skip("double precision requires JAX x64")
    dtype = jnp.float32 if precision == "single" else jnp.float64
    storage = jnp.float64 if precision == "double" else jnp.float32

    def make():
        return make_model(kind, dtype=dtype, param_dtype=storage)

    unsharded = make()
    p = parameters(unsharded)
    with execution(operators=True, tensor=2):
        mesh = tensor_mesh()
        m = nn.init_tensor_parallel(make)
        named = arrays_by_name(nnx.to_pure_dict(nnx.state(m, nnx.Param)))
        reference = arrays_by_name(p)
        plan = nn.tensor_parallel_plan(m)
        assert any(any(e.spec) for e in plan.parameters)
        for e in plan.parameters:
            value = named[e.path]
            assert value.dtype == storage
            dim = next(
                (
                    d % value.ndim
                    for pattern, d in PARTITIONED[kind].items()
                    if fnmatchcase(e.path, pattern)
                ),
                None,
            )
            spec = P(
                *(mesh.axis_names[-1] if i == dim else None for i in range(value.ndim))
            )
            assert value.sharding.is_equivalent_to(
                NamedSharding(mesh, spec), value.ndim
            ), e.path
            check_slices(
                value,
                reference[e.path],
                partitions=2 if dim is not None else 1,
                atol=3e-7 if storage == jnp.float32 else 3e-14,
            )
        _, _, state = nnx.split(m, nnx.Param, ...)
        _, _, original = nnx.split(unsharded, nnx.Param, ...)
        for v, r in zip(jax.tree.leaves(state), jax.tree.leaves(original), strict=True):
            check_slices(v, r, partitions=1, atol=1e-7)
        x = basis(4)
        with jax.set_mesh(mesh):
            result = jax.jit(m.__call__)(x)
        assert result.dtype == (
            jnp.complex64 if precision == "single" else jnp.complex128
        )
        tol = {"double": 4e-12, "mixed": 5e-7, "single": 4e-6}[precision]
        assert_owned(result, evaluate(kind, p, x), atol=tol, rtol=tol)


@pytest.mark.parametrize("kind", ["mlp", "rbm", "jastrow", "cnn", "gnn"])
def test_complex_parameters_retain_both_real_tangent_directions_on_tensor_devices(kind):
    def factory():
        return make_model(kind, dtype=jnp.complex64)

    original = factory()
    p = parameters(original)
    x = basis(4)
    w = np.linspace(-0.71, 0.82, len(x))
    with execution(operators=True, tensor=2):
        m = nn.init_tensor_parallel(factory)
        graph, params, other = nnx.split(m, nnx.Param, ...)

        def observable(q):
            logs = nnx.merge(graph, q, other)(x)
            return jnp.dot(
                jnp.asarray(w, dtype=logs.real.dtype), jnp.exp(2 * logs.real)
            )

        def oracle(q):
            return w @ np.exp(2 * evaluate(kind, q, x).real)

        for phase in (1, 1j):
            d = jax.tree.map(
                lambda a, scale=phase: (scale * a).astype(np.complex64), directions(p)
            )
            tangent = jax.tree.map(lambda a: a, params)
            nnx.replace_by_pure_dict(
                tangent,
                jax.tree.map(
                    lambda a, u: jax.device_put(u, a.sharding),
                    nnx.to_pure_dict(params),
                    d,
                ),
            )
            value, slope = jax.jit(lambda q, u: jax.jvp(observable, (q,), (u,)))(
                params, tangent
            )
            fd = (oracle(shifted(p, d, 2e-5)) - oracle(shifted(p, d, -2e-5))) / 4e-5
            np.testing.assert_allclose(value, oracle(p), atol=6e-6, rtol=4e-5)
            np.testing.assert_allclose(slope, fd, atol=2e-5, rtol=3e-4)
