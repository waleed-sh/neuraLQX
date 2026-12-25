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


"""Shape normalization for chain-aware statistics."""

from __future__ import annotations

from math import prod
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxValueError


def _moment_dtype(*values):
    """Use at least float32 for sums while retaining higher and complex precision."""
    return jnp.promote_types(jnp.result_type(*values, 0.0), jnp.float32)


def _complete_chains(values):
    """Keep the time series local when a caller explicitly partitions draws."""
    if jax.device_count() == 1:
        return values
    # Auto meshes already let the compiler choose a layout. Explicit axes
    # cannot slice the first draw or a half-chain across multiple workers.
    layout = jax.typeof(values).sharding
    if not any(layout.spec[1:]):
        return values
    # Move draw partitions to the chain dimension when it is divisible.
    # Keep existing chain ownership, replicating only the axes that do not fit.
    remaining = values.shape[0]
    axes = []
    for partition in layout.spec:
        if partition is None:
            continue
        for axis in partition if isinstance(partition, tuple) else (partition,):
            size = layout.mesh.shape[axis]
            if size > 1 and remaining % size == 0:
                axes.append(axis)
                remaining //= size
    spec = jax.sharding.PartitionSpec(
        tuple(axes) or None, *((None,) * (values.ndim - 1))
    )
    return jax.sharding.reshard(values, layout.update(spec=spec))


def as_chain_matrix(values: Any, *, chain_axis: int | None = 0) -> jax.Array:
    """Return values as ``(n_chains, samples_per_chain)``.

    Scalar inputs become one chain with one sample. Rank-1 inputs become one
    chain. Higher-rank inputs use ``chain_axis`` as the independent-chain axis
    and flatten all remaining axes into per-chain draws.
    """
    arr = jnp.asarray(values)
    if arr.ndim == 0:
        return arr.reshape((1, 1))
    if arr.ndim == 1 or chain_axis is None:
        if jax.device_count() == 1:
            return arr.reshape((1, -1))
        return _complete_chains(arr[None]).reshape((1, -1))
    axis = int(chain_axis)
    if axis < 0:
        axis += arr.ndim
    if axis < 0 or axis >= arr.ndim:
        raise NeuralqxValueError(
            f"chain_axis={chain_axis} is invalid for shape {arr.shape}."
        )
    arr = _complete_chains(jnp.moveaxis(arr, axis, 0))
    return arr.reshape((arr.shape[0], prod(arr.shape[1:])))


def flattened_sample_count(values: Any) -> int:
    """Return total number of scalar samples in ``values``."""
    return int(jnp.asarray(values).size)


__all__ = ["as_chain_matrix", "flattened_sample_count"]
