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


"""Numerical layer examples with known contractions, reductions and index maps."""

import numpy as np

from neuralqx.nn import layers

from .reference import affine
from .reference import periodic_convolution

LAYERS = ("linear", "conv", "embed", "layer_norm", "rms_norm", "graph", "sequential")


def layer_case(name, seed=27, *, features=4):
    x = np.arange(12 * features, dtype=np.float32).reshape(3, 4, features) / 17 - 1
    if name == "linear":
        return (
            layers.Linear(features, 2 * features, rngs=seed),
            (x,),
            lambda p, x: affine(x, p),
        )
    if name == "conv":
        return (
            layers.Conv(features, 2 * features, (3,), padding="CIRCULAR", rngs=seed),
            (x,),
            lambda p, x: periodic_convolution(x, p["kernel"], p["bias"]),
        )
    if name == "embed":
        ids = np.array([[0, 2, 2, 5], [1, 3, 4, 0], [5, 4, 0, 1]], np.int32)
        return (
            layers.Embed(6, features, rngs=seed),
            (ids,),
            lambda p, x: p["embedding"][x],
        )
    if name in ("layer_norm", "rms_norm"):
        cls = layers.LayerNorm if name == "layer_norm" else layers.RMSNorm
        # Vary the shape of each row as well as its mean. A reduction across
        # configurations or just one tensor shard then changes the answer.
        x = np.cos(np.arange(x.size).reshape(x.shape) * 0.79).astype(np.float32)

        def normalized(p, x):
            x = np.asarray(x, dtype=np.float64)
            y = x - x.mean(-1, keepdims=True) if name == "layer_norm" else x
            return y / np.sqrt((y**2).mean(-1, keepdims=True) + 2e-4) * p[
                "scale"
            ] + p.get("bias", 0)

        return cls(features, epsilon=2e-4, rngs=seed), (x,), normalized
    if name == "graph":
        send = np.array([0, 2, 0], np.int32)
        recv = np.array([1, 1, 2], np.int32)
        inverse = np.array([1, 0.5, 1, 1], np.float32)

        def aggregate(p, x, send, recv, inverse):
            neighbors = np.zeros_like(x)
            for i, j in zip(send, recv, strict=True):
                neighbors[..., j, :] += x[..., i, :] * inverse[j]
            return np.tanh(
                affine(x, p["self_map"]) + affine(neighbors, p["neighbor_map"])
            )

        return (
            layers.GraphConv(features, 2 * features, activation="tanh", rngs=seed),
            (x, send, recv, inverse),
            aggregate,
        )
    model = layers.Sequential(
        layers.Linear(features, 2 * features, rngs=seed),
        layers.Activation("tanh"),
        layers.Linear(2 * features, features, rngs=seed + 1),
    )
    return (
        model,
        (x,),
        lambda p, x: affine(np.tanh(affine(x, p["layers"][0])), p["layers"][2]),
    )
