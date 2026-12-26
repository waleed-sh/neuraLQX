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


"""Independent finite wavefunctions for the shipped architectures."""

from itertools import product

import jax.numpy as jnp
import numpy as np
from flax import nnx
from scipy.special import logsumexp

import jax
from neuralqx import nn

MODELS = ("mlp", "rbm", "jastrow", "cnn", "gnn", "rnn")


def make_model(
    kind,
    *,
    sites=4,
    width=4,
    complex_output=True,
    seed=19,
    dtype=jnp.float32,
    mode="on",
    **kwargs,
):
    common = dict(
        complex_output=complex_output,
        dtype=dtype,
        param_dtype=dtype,
        connection_policy=nn.ConnectionPolicy(mode=mode, max_changes=2),
        rngs=seed,
    )
    common.update(kwargs)
    if kind == "mlp":
        return nn.MLP(sites, (width, width), activation="tanh", input_scale=2, **common)
    if kind == "rbm":
        return nn.RBM(sites, width, input_scale=2, **common)
    if kind == "jastrow":
        return nn.Jastrow(sites, **common)
    if kind == "cnn":
        return nn.CNN(sites, (width, width), activation="tanh", **common)
    if kind == "gnn":
        return nn.GNN(
            sites,
            [(i, i + 1) for i in range(sites - 2)],
            directed=True,
            width=width,
            depth=2,
            activation="tanh",
            input_scale=2,
            **common,
        )
    return nn.AutoregressiveRNN(sites, width, local_states=(1, 0), **common)


def parameters(model):
    return jax.tree.map(np.asarray, nnx.to_pure_dict(nnx.state(model, nnx.Param)))


def affine(x, p):
    return x @ p["kernel"] + p.get("bias", 0)


def periodic_convolution(x, kernel, bias):
    spatial = kernel.shape[:-2]
    axes = tuple(range(-1 - len(spatial), -1))
    out = bias
    for offset in np.ndindex(spatial):
        shifts = tuple((k - 1) // 2 - i for k, i in zip(spatial, offset, strict=True))
        out = out + np.roll(x, shifts, axis=axes) @ kernel[offset]
    return out


def evaluate(kind, p, x):
    x = np.asarray(x, dtype=np.float64)
    if kind == "mlp":
        y = x / 2
        for layer in p["hidden"].values():
            y = np.tanh(affine(y, layer))
        channels = affine(y, p["head"])
    elif kind == "rbm":
        visible = affine(x / 2, p["visible"])
        h = affine(x / 2, p["hidden"]).reshape((*x.shape[:-1], -1, visible.shape[-1]))
        channels = visible + np.log(np.cosh(h)).sum(-2) / np.sqrt(h.shape[-2])
    elif kind == "jastrow":
        channels = (
            0.5 * np.einsum("...i,ijc,...j->...c", x, p["coupling"], x)
            + x @ p["linear"]
        )
    elif kind == "cnn":
        y = x[..., None]
        for layer in p["convolutions"].values():
            y = np.tanh(periodic_convolution(y, layer["kernel"], layer["bias"]))
        channels = affine(np.tanh(affine(y.mean(-2), p["readout"])), p["head"])
    elif kind == "gnn":
        y = np.tanh(affine(x[..., None] / 2, p["encoder"]) + p.get("node_embedding", 0))
        for layer in p["messages"].values():
            neighbors = np.zeros_like(y)
            neighbors[..., 1:-1, :] = y[..., :-2, :]
            y = (
                y
                + np.tanh(
                    affine(y, layer["self_map"])
                    + affine(neighbors, layer["neighbor_map"])
                )
            ) / np.sqrt(2)
        channels = affine(np.tanh(affine(y.mean(-2), p["readout"])), p["head"])
    else:
        valid = np.all((x == 0) | (x == 1), axis=-1)
        h = np.zeros((*x.shape[:-1], p["recurrent"]["kernel"].shape[0]))
        value = np.zeros(x.shape[:-1], np.complex128 if "phase" in p else np.float64)
        for label in np.moveaxis(x.astype(int).clip(0, 1), -1, 0):
            logits = affine(h, p["probability"])
            value += 0.5 * (
                np.take_along_axis(logits, label[..., None], -1)[..., 0]
                - logsumexp(logits, axis=-1)
            )
            if "phase" in p:
                value += (
                    1j
                    * np.take_along_axis(affine(h, p["phase"]), label[..., None], -1)[
                        ..., 0
                    ]
                )
            h = np.tanh(affine(h, p["recurrent"]) + p["embedding"]["embedding"][label])
        return np.where(valid, value, -np.inf)
    return (
        channels[..., 0]
        if channels.shape[-1] == 1
        else channels[..., 0] + 1j * channels[..., 1]
    )


def basis(sites):
    return np.array(list(product((0, 1), repeat=sites)), dtype=np.int32)


def adjacent_label_rnn():
    return nn.AutoregressiveRNN(
        8,
        4,
        local_states=np.asarray([2**24, 2**24 + 1], np.int32),
        connection_policy=nn.ConnectionPolicy(mode="on"),
        rngs=8,
    )


def check_adjacent_label_connections(model, floating_sources, chunk, place=jnp.asarray):
    base = 2**24
    sources = np.full((4, 8), base, dtype=np.float32 if floating_sources else np.int32)
    targets = np.full((8, 8), base, dtype=np.int32 if floating_sources else np.float32)
    owners = np.asarray([0, 1, 2, 0, 1, 2, 3, 3], np.int32)
    # Distinct states differ before or inside the cached prefix. Invalid owners
    # still have legitimate targets, and an invalid target has zero amplitude.
    integers = targets if floating_sources else sources
    integers[0, 0] += 1
    integers[1, 5] += 1
    sources[2, -1] = base + 4
    targets[-1, 0] = base + 4
    categories = targets.astype(np.int64) - base
    source, target, owner = map(place, (sources, targets, owners))
    graph, params, state = nnx.split(model, nnx.Param, ...)

    def wave(q):
        m = nnx.merge(graph, q, state)
        return jnp.exp(m.connected_log_value(source, target, owner, chunk_size=chunk))

    values, derivative = jax.jit(lambda q: jax.jvp(wave, (q,), (q,)))(params)
    p = parameters(model)

    def reference(step):
        return np.exp(evaluate("rnn", shifted(p, p, step), categories))

    np.testing.assert_allclose(values, reference(0), atol=2e-7, rtol=2e-5)
    np.testing.assert_allclose(
        derivative, (reference(2e-4) - reference(-2e-4)) / 4e-4, atol=4e-7, rtol=3e-4
    )


def directions(p, seed=341):
    rng = np.random.default_rng(seed)
    return jax.tree.map(
        lambda a: (rng.normal(size=a.shape) / np.sqrt(a.size)).astype(a.dtype), p
    )


def shifted(p, direction, step):
    return jax.tree.map(
        lambda a, d: np.asarray(a, np.result_type(a, np.float64)) + step * d,
        p,
        direction,
    )


def coordinate_gradient(energy, p):
    # Evaluate in double precision even for a float32 parameterization.
    # Perturb one real parameter at a time, keeping all other coordinates fixed.
    working = jax.tree.map(lambda v: np.array(v, dtype=np.float64, copy=True), p)
    result = jax.tree.map(np.zeros_like, working)
    eps = 1e-5
    for v, g in zip(jax.tree.leaves(working), jax.tree.leaves(result), strict=True):
        for i in np.ndindex(v.shape):
            saved = v[i]
            v[i] = saved + eps
            plus = energy(working)
            v[i] = saved - eps
            minus = energy(working)
            v[i] = saved
            g[i] = (plus - minus) / (2 * eps)
    return result
