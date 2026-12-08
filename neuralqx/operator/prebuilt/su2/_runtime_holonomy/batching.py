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


"""Evaluate distinct local spin and path keys in fixed-size JAX batches."""

import jax.numpy as jnp

import jax


def _map_distinct(keys, evaluate, auxiliary=(), *, sequential=False, deduplicate=True):
    """Evaluate local integer keys once, in bounded on-device blocks."""
    count = len(keys)
    if deduplicate:
        unique, first, inverse, counts = jnp.unique(
            keys,
            axis=0,
            return_index=True,
            return_inverse=True,
            return_counts=True,
            size=count,
        )
    else:
        unique = keys
        first = inverse = jnp.arange(count)
        counts = jnp.ones(count, dtype=jnp.int32)
    block = min(32, count)
    padding = (-count) % block

    def chunks(array):
        padded = jnp.pad(array, ((0, padding), *((0, 0) for _ in array.shape[1:])))
        return padded.reshape((-1, block, *array.shape[1:]))

    data = (
        chunks(unique),
        jax.tree_util.tree_map(lambda a: chunks(a[first]), auxiliary),
        chunks(counts > 0),
    )

    def calculate(batch):
        rows, extra, _ = batch
        if sequential:
            return jax.lax.map(lambda x: evaluate(*x), (rows, extra))
        return jax.vmap(evaluate)(rows, extra)

    shape = jax.eval_shape(calculate, jax.tree_util.tree_map(lambda a: a[0], data))

    def remaining(batch):
        return jax.lax.cond(
            jnp.any(batch[2]),
            calculate,
            lambda _: jax.tree_util.tree_map(
                lambda a: jnp.zeros(a.shape, a.dtype), shape
            ),
            batch,
        )

    result = jax.lax.map(remaining, data)
    return jax.tree_util.tree_map(
        lambda a: a.reshape((-1, *a.shape[2:]))[inverse], result
    )


@jax.jit
def _take_rows(arrays, indices):
    # A cache miss needs all volume columns for the same source rows.
    # Gather the pytree in one dispatch instead of dispatching every leaf.
    return jax.tree_util.tree_map(lambda a: a[indices], arrays)
