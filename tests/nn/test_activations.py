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


"""Scalar laws, complex domains and derivatives of registered activations."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import expit
from scipy.special import logsumexp

import jax
from neuralqx.nn import activations as a


def reference(name, x):
    def sp(z):
        return np.logaddexp(0, z)

    def hard(z):
        return np.clip(z / 6 + 0.5, 0, 1)

    if name.startswith("reim_"):
        return (
            reference(name[5:], x.real) + 1j * reference(name[5:], x.imag)
            if np.iscomplexobj(x)
            else reference(name[5:], x)
        )
    formulas = {
        "celu": lambda z: np.maximum(z, 0) + np.minimum(np.expm1(z), 0),
        "elu": lambda z: np.where(z > 0, z, np.expm1(z)),
        "gelu": lambda z: 0.5
        * z
        * (1 + np.tanh(np.sqrt(2 / np.pi) * (z + 0.044715 * z**3))),
        "glu": lambda z: np.split(z, 2, axis=-1)[0] * expit(np.split(z, 2, axis=-1)[1]),
        "hard_sigmoid": hard,
        "hard_silu": lambda z: z * hard(z),
        "hard_swish": lambda z: z * hard(z),
        "hard_tanh": lambda z: np.clip(z, -1, 1),
        "identity": lambda z: z,
        "leaky_relu": lambda z: np.where(z >= 0, z, 0.01 * z),
        "log_sigmoid": lambda z: -sp(-z),
        "log_softmax": lambda z: z - logsumexp(z, axis=-1, keepdims=True),
        "logcosh": lambda z: np.log(np.cosh(z)),
        "mish": lambda z: z * np.tanh(sp(z)),
        "relu": lambda z: np.maximum(z, 0),
        "relu6": lambda z: np.clip(z, 0, 6),
        "selu": lambda z: 1.0507009873554805
        * np.where(z > 0, z, 1.6732632423543772 * np.expm1(z)),
        "sigmoid": expit,
        "silu": lambda z: z * expit(z),
        "swish": lambda z: z * expit(z),
        "soft_sign": lambda z: z / (1 + abs(z)),
        "softmax": lambda z: np.exp(z - logsumexp(z, axis=-1, keepdims=True)),
        "softplus": sp,
        "sparse_plus": lambda z: np.where(
            z <= -1, 0, np.where(z >= 1, z, (z + 1) ** 2 / 4)
        ),
        "sparse_sigmoid": lambda z: np.clip((z + 1) / 2, 0, 1),
        "squareplus": lambda z: (z + np.sqrt(z * z + 4)) / 2,
        "tanh": np.tanh,
    }
    return formulas[name](x)


BUILTINS = tuple(a.available_activations())


@pytest.mark.parametrize("name", BUILTINS)
def test_registered_forward_and_directional_derivative(name):
    x = np.array([[-3.4, -0.78, 0.24, 1.67], [0.42, -0.57, 2.1, 7.2]])
    v = np.array([[0.12, 0.34, -0.6, 0.2], [-0.81, 0.4, 0.91, -0.64]])
    f = a.get_activation(name)
    out, dy = jax.jit(lambda z, d: jax.jvp(f, (z,), (d,)))(x, v)
    np.testing.assert_allclose(out, reference(name, x), atol=1e-6, rtol=2e-6)
    expected = (reference(name, x + 1e-4 * v) - reference(name, x - 1e-4 * v)) / 2e-4
    np.testing.assert_allclose(dy, expected, rtol=5e-5, atol=1e-6)


@pytest.mark.parametrize("name", BUILTINS)
def test_complex_domain_matches_the_declared_extension(name):
    x = jnp.array([-0.31 + 0.18j, 0.42 - 0.27j, 0.32 + 0.1j, -0.29 + 0.48j])
    spec = a.activation_spec(name)
    if not spec.supports_complex:
        with pytest.raises(TypeError):
            a.get_activation(name, dtype=x.dtype)
        with pytest.raises(TypeError):
            spec.function(x)
        return
    if name == "glu":
        expected = np.asarray(x[:2]) / (1 + np.exp(-np.asarray(x[2:])))
    elif name in ("silu", "swish", "sigmoid"):
        z = np.asarray(x)
        expected = (1 if name == "sigmoid" else z) / (1 + np.exp(-z))
    else:
        expected = reference(name, np.asarray(x))
    np.testing.assert_allclose(
        jax.jit(spec.function)(x), expected, rtol=2e-6, atol=3e-7
    )


def test_logcosh_remains_finite_and_retains_the_principal_phase():
    x = jnp.array([1000 + 8j, -1100 - 3.8j])
    z = np.where(x.real >= 0, x, -x)
    y = np.asarray(a.logcosh(x))
    np.testing.assert_allclose(y.real, abs(x.real) - np.log(2), rtol=2e-7)
    np.testing.assert_allclose(np.exp(1j * y.imag), np.exp(1j * z.imag), atol=8e-7)
    np.testing.assert_allclose(
        a.logcosh(jnp.array([0, 1, 2])), np.log(np.cosh([0, 1, 2])), atol=3e-7
    )
