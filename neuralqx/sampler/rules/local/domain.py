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


"""Local-space domain helpers for local transition rules."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.hilbert.local.explicit import ExplicitLocalSpace
from neuralqx.hilbert.local.range import _integer_range_indices


def local_range_parameters(
    hilbert, dtype
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Return arithmetic local-space metadata when every site is range-like."""
    if not all(
        all(hasattr(local_space, name) for name in ("start", "step", "size"))
        for local_space in hilbert.local_spaces
    ):
        return None

    out_dtype = np.dtype(dtype)
    starts = np.asarray(
        [local_space.start for local_space in hilbert.local_spaces],
        dtype=out_dtype,
    )
    steps = np.asarray(
        [local_space.step for local_space in hilbert.local_spaces],
        dtype=out_dtype,
    )
    sizes = np.asarray(
        [int(local_space.size) for local_space in hilbert.local_spaces],
        dtype=np.int32,
    )
    return (
        jnp.asarray(starts, dtype=dtype),
        jnp.asarray(steps, dtype=dtype),
        jnp.asarray(sizes, dtype=jnp.int32),
    )


def all_local_sizes_equal(hilbert, size: int) -> bool:
    """Return whether every flat site has the same local cardinality."""
    return all(int(local_size) == int(size) for local_size in hilbert.local_sizes)


def homogeneous_binary_flip_parameters(
    hilbert, dtype
) -> tuple[jax.Array, jax.Array] | None:
    """Return scalar ``(start, step)`` for a homogeneous binary range space."""
    spaces = hilbert.local_spaces
    first = spaces[0]
    start = first.start
    step = first.step
    if not all(space.start == start and space.step == step for space in spaces):
        return None
    return (
        jnp.asarray(start, dtype=dtype),
        jnp.asarray(step, dtype=dtype),
    )


def binary_flip_values(hilbert, dtype, starts, steps, sites, current_values):
    """Select the other stored endpoint without forming their rounded sum."""
    endpoints = homogeneous_binary_flip_parameters(hilbert, dtype)
    start, step = (starts[sites], steps[sites]) if endpoints is None else endpoints
    return jnp.where(current_values == start, start + step, start)


def binary_table_flip_values(hilbert, sites, current_values):
    """Choose the opposite stored label, including non-arithmetic domains."""
    spaces = hilbert.local_spaces
    dtype = current_values.dtype
    first = spaces[0]
    if all(space is first for space in spaces):
        # A homogeneous lattice needs only two scalar constants.
        pair = first.all_values(dtype=dtype)
    elif all(type(space) is ExplicitLocalSpace for space in spaces):
        # Build one constant, even for large tables of distinct explicit pairs.
        pairs = np.asarray([space.values for space in spaces], dtype=dtype)
        pair = jnp.asarray(pairs)[sites]
    else:
        # Custom domains may construct their table with traced JAX operations.
        pairs = jnp.stack([space.all_values(dtype=dtype) for space in spaces])
        pair = pairs[sites]
    return jnp.where(current_values == pair[..., 0], pair[..., 1], pair[..., 0])


def local_value_table(hilbert, dtype) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Build padded local-value and validity tables for heterogeneous spaces."""
    local_sizes = tuple(int(size) for size in hilbert.local_sizes)
    max_size = max(local_sizes)
    rows = []
    masks = []
    out_dtype = np.dtype(dtype)
    for local_space, size in zip(hilbert.local_spaces, local_sizes, strict=True):
        values = local_space_values_numpy(local_space, out_dtype).reshape((size,))
        if size < max_size:
            pad = np.broadcast_to(values[:1], (max_size - size,))
            values = np.concatenate((values, pad), axis=0)
        rows.append(values)
        masks.append(np.arange(max_size) < size)
    return (
        jnp.asarray(np.stack(rows, axis=0), dtype=dtype),
        jnp.asarray(np.stack(masks, axis=0), dtype=jnp.bool_),
        jnp.asarray(local_sizes, dtype=jnp.int32),
    )


def local_space_values_numpy(local_space, dtype: np.dtype) -> np.ndarray:
    """Materialize local-space values on host for static transition metadata."""
    if hasattr(local_space, "values"):
        return np.asarray(local_space.values, dtype=dtype)
    if all(hasattr(local_space, name) for name in ("start", "step", "size")):
        indices = np.arange(int(local_space.size), dtype=np.int64)
        return (
            np.asarray(local_space.start, dtype=dtype)
            + indices.astype(dtype) * np.asarray(local_space.step, dtype=dtype)
        ).astype(dtype)
    # The domain is static even when its user-defined table is built with JAX
    # arithmetic inside a compiled transition.
    with jax.ensure_compile_time_eval():
        return np.asarray(
            jax.device_get(local_space.all_values(dtype=dtype)), dtype=dtype
        )


def range_indices(values: jax.Array, starts: jax.Array, steps: jax.Array) -> jax.Array:
    """Recover the current grid index before choosing a different label."""
    if jnp.issubdtype(values.dtype, jnp.integer):
        return _integer_range_indices(values, starts, steps)
    return jnp.rint((values - starts) / steps).astype(jnp.int32)


def values_equal(values: jax.Array, candidates: jax.Array) -> jax.Array:
    """Compare discrete basis labels in their stored dtype."""
    return candidates == values[:, None]


__all__ = [
    "all_local_sizes_equal",
    "homogeneous_binary_flip_parameters",
    "local_range_parameters",
    "local_space_values_numpy",
    "local_value_table",
    "values_equal",
]
