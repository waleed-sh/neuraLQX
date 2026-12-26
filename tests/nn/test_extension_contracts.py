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


"""Custom activations, projector rows and the model interface for user extensions."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx import nn
from neuralqx.nn import projectors as pr
from neuralqx.nn.activations import registry
from neuralqx.nn.projectors.utils import log_values
from neuralqx.nn.projectors.utils import mask_log_values
from neuralqx.nn.utils.initialization import compute_dtype


def test_registering_replacing_and_reusing_an_activation_preserves_existing_models(
    monkeypatch,
):
    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    def quadratic(field):
        return field * field

    first = nn.activation(name="custom", elementwise=True)(quadratic)
    layer = nn.layers.Activation("custom")
    np.testing.assert_allclose(first(field=3.0), 9.0)
    with pytest.raises(TypeError):
        first(field=jnp.asarray(0.2j))
    assert nn.get_activation(quadratic) is first
    with pytest.raises(ValueError):
        nn.activation(quadratic, name="custom")
    second = nn.activation(first, name="renamed")
    assert registry.activation_spec(second).elementwise
    nn.activation(lambda x: 2 * x, name="custom", replace=True)
    np.testing.assert_allclose(layer(3.0), 9.0)
    np.testing.assert_allclose(nn.get_activation("custom")(3.0), 6.0)
    with pytest.raises(ValueError):
        nn.get_activation("no_such_activation")
    with pytest.raises(TypeError):
        nn.get_activation(12)
    with pytest.raises(TypeError):
        nn.activation(12)
    with pytest.raises(ValueError):
        nn.activation(quadratic, name=" ")
    with pytest.raises(TypeError):
        nn.activation(quadratic, supports_complex=1)
    with pytest.raises(TypeError):
        nn.reim(lambda x: x + 1j)(2 + 1j)
    np.testing.assert_allclose(nn.reim(first)(3), 9)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.complex64])
def test_inferred_compute_dtype_preserves_stored_parameters(dtype):
    assert compute_dtype(None, dtype) == jnp.dtype(dtype)


@pytest.mark.parametrize(
    "bad",
    ["missing-row", "bad-batch", "empty", "wrong-ket-width", "wrong-coefficients"],
)
def test_coherent_projection_rejects_ambiguous_operator_rows(bad):
    class Bad(pr.RowProjector, register=False):
        def connections(self, states):
            p = states[:, None, :]
            c = jnp.ones(p.shape[:-1])
            return {
                "missing-row": (states, c),
                "bad-batch": (p[:1], c[:1]),
                "empty": (p[:, :0], c[:, :0]),
                "wrong-ket-width": (p[..., :1], c),
                "wrong-coefficients": (p, c[:, 0]),
            }[bad]

    x = jnp.ones((3, 2))
    with pytest.raises(ValueError, match="shapes"):
        Bad().project(lambda y: y.sum(-1), x)
    with pytest.raises(ValueError):
        log_values(x, x)
    with pytest.raises(TypeError):
        log_values(jnp.ones(3, jnp.int32), x)
    with pytest.raises(ValueError):
        mask_log_values(jnp.ones(3), jnp.array([0, 1, 0]))
    with pytest.raises(ValueError):
        mask_log_values(jnp.ones(3), jnp.array([False]))


@pytest.mark.parametrize(
    "name,args,options",
    [
        ("MLP", (4, (4,)), {}),
        ("RBM", (4, 3), {}),
        ("Jastrow", (4,), {}),
        ("CNN", ((2, 2), (3,)), {}),
        ("GNN", (4, [(0, 1), (1, 2)]), {"width": 4}),
        ("AutoregressiveRNN", (4, 3), {}),
    ],
)
def test_linen_model_variable_roundtrip_jit_and_gradient(name, args, options):
    from flax import serialization

    m = getattr(nn.models.linen, name)(*args, **options)
    x = jnp.array([[0, 1, 1, 0], [1, 0, 1, 0], [0, 0, 0, 1]])
    variables = m.init(jax.random.key(31), x)
    restored = serialization.from_bytes(variables, serialization.to_bytes(variables))
    np.testing.assert_allclose(
        jax.jit(m.apply)(restored, x),
        jax.vmap(lambda r: m.apply(variables, r))(x),
        atol=8e-7,
    )
    grad = jax.grad(lambda p: m.apply({"params": p}, x).real.sum())(variables["params"])
    assert all(np.isfinite(a).all() for a in jax.tree.leaves(grad))
