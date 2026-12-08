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


"""Analytic wavefunctions and ordinary NumPy derivatives for finite-state quantum geometry."""

import jax.numpy as jnp
import numpy as np

from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import levels

LABELS = np.array([[0, 1, 1], [2, 3, 2]], dtype=np.int32)
WEIGHTS = np.array([[1.0, 0.0, 4.0], [2.0, 5.0, 3.0]])
U = np.array([-1.0, 0.3, 1.1, 1.8])
V = np.array([0.75, -1.0, 0.5, -0.2])
F = U + 0.4j * V
G = V + 0.3j * np.array([0.0, 1.0, -0.7, 0.2])
Z = np.array([0.21 + 0.32j, -0.15 + 0.48j])


def real_wave(params, sigma):
    w = params["w"]
    i = sigma[..., 0].astype(jnp.int32)
    return w[0] * jnp.asarray(U)[i] + w[1] * jnp.asarray(V)[i]


def holomorphic_wave(params, sigma):
    w = params["w"]
    i = sigma[..., 0].astype(jnp.int32)
    return w[0] * jnp.asarray(F)[i] + w[1] * jnp.asarray(G)[i]


def complex_wave(params, sigma):
    w = params["w"]
    i = sigma[..., 0].astype(jnp.int32)
    return (
        w[0] * jnp.asarray(F)[i]
        + jnp.conj(w[1]) * jnp.asarray(G)[i]
        + 0.3 * jnp.abs(w[0]) ** 2 * jnp.asarray(V)[i]
    )


def state_for(mode):
    model = {
        "real": real_wave,
        "complex": complex_wave,
        "holomorphic": holomorphic_wave,
    }[mode]
    state = VariationalState(
        sampler=MetropolisLocal(levels(4), n_chains=2),
        apply_fn=model,
        parameters={"w": jnp.asarray(Z.real if mode == "real" else Z)},
        n_samples=LABELS.size,
        seed=13,
    )
    state.samples = jnp.asarray(LABELS[..., None])
    return state


def derivatives(mode):
    if mode == "real":
        return np.stack([U, V], axis=1)
    if mode == "holomorphic":
        return np.stack([F, G], axis=1)
    return np.stack(
        [F + 0.6 * Z[0].real * V, G, 1j * F + 0.6 * Z[0].imag * V, -1j * G], axis=1
    )


def covariance(mode, labels=LABELS, weights=None, shift=0):
    jac = derivatives(mode)[np.asarray(labels).reshape(-1)]
    p = np.ones(len(jac)) if weights is None else np.asarray(weights).reshape(-1)
    p = p / p.sum()
    mean = p @ jac
    gram = jac.conj().T @ (p[:, None] * jac) - np.outer(mean.conj(), mean)
    if mode != "holomorphic":
        gram = gram.real
    return gram + shift * np.eye(len(gram))


def pack(vector, mode):
    if mode == "complex":
        a, b = np.split(np.asarray(vector), 2)
        return {"w": jnp.asarray(a + 1j * b)}
    return {"w": jnp.asarray(vector)}


def unpack(tree, mode):
    value = np.asarray(tree["w"])
    return np.r_[value.real, value.imag] if mode == "complex" else value
