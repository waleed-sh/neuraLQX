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

"""Public symbolic rows selected before constructing connected states."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator.symbolic.compiler.lowering import kernel_lowerer as lowering
from neuralqx.operator.symbolic.compiler.lowering.coalescing import compact_connections
from neuralqx.operator.symbolic.compiler.lowering.coordinate_maps import CoordinateMap

pytestmark = pytest.mark.jaxjit


def _gather_shapes(graph):
    for eqn in graph.eqns:
        if eqn.primitive.name == "gather":
            yield eqn.invars[0].aval.shape
        for value in jax.tree.leaves(eqn.params):
            nested = getattr(value, "jaxpr", value)
            if hasattr(nested, "eqns"):
                yield from _gather_shapes(nested)


@pytest.mark.parametrize("kind", ["xor", "add", "replace", "unary"])
def test_selected_descriptors_preserve_padding_and_weight_derivatives(kind):
    table = np.array([[0, 1], [1, 0], [1, 1]], np.int32)
    mapping = {
        "xor": CoordinateMap("xor", table),
        "add": CoordinateMap("add", -table),
        "replace": CoordinateMap(
            "replace", np.array([[0, 2], [1, 0], [0, 0]], np.int32), table != 0
        ),
        "unary": CoordinateMap("unary", table != 0, changes=((0, 1), (1, 2), (2, 0))),
    }[kind]
    states = jnp.asarray(list(product(range(3), repeat=2))[:8], jnp.int32)
    live = jnp.asarray(list(product((False, True), repeat=3)))
    mels = live * jnp.array([1.5, -2.0, 4.0], jnp.float32)
    tangent = jnp.arange(mels.size, dtype=mels.dtype).reshape(mels.shape)
    full = mapping.apply(states)

    def eager(values):
        return jax.vmap(compact_connections)(full, values)

    def deferred(values):
        return lowering._selected_connections(mapping, states, values)

    for actual, expected in zip(jax.jit(deferred)(mels), eager(mels), strict=True):
        np.testing.assert_array_equal(actual, expected)

    def derivatives(fn):
        def weights(values):
            return fn(values)[1]

        _, jvp = jax.jvp(weights, (mels,), (tangent,))
        _, pullback = jax.vjp(weights, mels)
        return jvp, pullback(tangent)[0]

    for actual, expected in zip(derivatives(deferred), derivatives(eager), strict=True):
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize(
    "dtype, low, high, lookups",
    [
        (np.int8, 0, 7, 1),
        (np.uint8, 0, 7, 1),
        (np.int8, -128, 127, 2),
        (np.uint8, 0, 255, 2),
    ],
)
def test_replacement_markers_never_hide_real_writes(dtype, low, high, lookups):
    # Use both dtype limits as source labels. Only the set of written
    # literals determines whether one of them can mark an unchanged site.
    limits = np.iinfo(dtype)
    states = jnp.asarray([[limits.min, limits.max, 3], [4, 5, 6]], dtype)
    mapping = CoordinateMap(
        "replace",
        np.array([[0, low, 0], [high, 0, low]], dtype),
        np.array([[False, True, False], [True, False, True]]),
    )
    indices = jnp.asarray([[1, 0], [0, 2]], jnp.int32)

    def selected(x, ids):
        return mapping.apply(x, indices=ids)

    result = jax.jit(selected)(states, indices)
    expected = np.array(
        [
            [[high, limits.max, low], [limits.min, low, 3]],
            [[4, low, 6], [0, 0, 0]],
        ],
        dtype,
    )
    np.testing.assert_array_equal(result, expected)
    assert result.dtype == expected.dtype
    ir = jax.make_jaxpr(selected)(states, indices)
    assert list(_gather_shapes(ir.jaxpr)).count((2, 3)) == lookups
