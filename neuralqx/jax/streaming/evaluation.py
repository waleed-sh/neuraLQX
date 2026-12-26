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


"""Chunked evaluation helpers for batched model calls."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.utils.errors import NeuralqxValueError


def apply_batched(
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    states: Any,
    *,
    chunk_size: int | None = None,
    layout: NamedSharding | None = None,
) -> jax.Array:
    """Evaluate a batch, chunking within each known sample partition."""
    arr = jnp.asarray(states)
    if chunk_size is None:
        return jnp.asarray(apply_fn(parameters, arr))
    if chunk_size <= 0:
        raise NeuralqxValueError("chunk_size must be positive.")
    if arr.shape[0] <= int(chunk_size):
        return jnp.asarray(apply_fn(parameters, arr))
    if layout is not None:
        return _apply_partitioned(apply_fn, parameters, arr, int(chunk_size), layout)
    return _apply_batched_chunked(apply_fn, parameters, arr, int(chunk_size))


@partial(jax.jit, static_argnames=("apply_fn", "chunk_size", "layout"))
def _apply_partitioned(apply_fn, parameters, states, chunk_size, layout):
    # Partition before padding and scanning. Otherwise even aligned global
    # chunks can cause every device to evaluate the entire sample batch.
    axis = layout.spec[0]

    def local(params, batch):
        # Sum parameter cotangents once, outside the local chunk loop.
        return apply_batched(
            apply_fn, varying_over(params, axis), batch, chunk_size=chunk_size
        )

    return shard_map(
        local, mesh=layout.mesh, in_specs=(P(), P(axis)), out_specs=P(axis)
    )(parameters, states)


def _apply_batched_chunked(
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    states: jax.Array,
    chunk_size: int,
) -> jax.Array:
    if isinstance(states, jax.core.Tracer) and jax.device_count() > 1:
        from neuralqx.utils.frameworks.tensor_parallel import prepare_tensor_evaluation

        apply_fn, parameters = prepare_tensor_evaluation(apply_fn, parameters)
    n_states = int(states.shape[0])
    n_chunks = (n_states + chunk_size - 1) // chunk_size
    padded_size = n_chunks * chunk_size
    pad = padded_size - n_states
    if pad:
        fill = jnp.broadcast_to(states[-1:], (pad, *states.shape[1:]))
        states = jnp.concatenate((states, fill), axis=0)

    chunks = states.reshape((n_chunks, chunk_size, *states.shape[1:]))
    # Chunking the forward call alone does not bound reverse-mode memory:
    # without rematerialization, map's VJP retains every chunk's activations.
    # Recompute one chunk during its pullback instead of retaining the network
    # activations for all padded operator connections.
    evaluate_chunk = jax.checkpoint(lambda chunk: apply_fn(parameters, chunk))
    values = jax.lax.map(evaluate_chunk, chunks)
    return values.reshape((padded_size, *values.shape[2:]))[:n_states]


def apply_connected(apply_fn, parameters, sources, targets, owners, *, chunk_size=None):
    """Evaluate target log amplitudes using an optional exact model capability.

    ``owners`` maps each target to its source row. Ordinary callable models
    retain chunked full evaluation. Dispatch occurs during tracing and uses
    neither host inspection of array values nor a parameter-name convention.
    """
    connected = getattr(apply_fn, "connected_log_value", None)
    if callable(connected):
        return connected(parameters, sources, targets, owners, chunk_size=chunk_size)
    return apply_batched(apply_fn, parameters, targets, chunk_size=chunk_size)


__all__ = ["apply_batched", "apply_connected"]
