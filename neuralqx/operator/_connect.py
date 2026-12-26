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


"""JIT entry points for computational operators."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.streaming import stream_flattened_kernel


@jax.jit
def direct_connected_components(
    operator: Any, states_2d: jax.Array
) -> tuple[jax.Array, jax.Array]:
    """Run an operator kernel on a rank-2 state batch."""
    return operator._get_conn_padded_batch_kernel(states_2d)


def streamed_connected_components(
    operator: Any,
    states_2d: jax.Array,
    *,
    chunk_size: int,
) -> tuple[jax.Array, jax.Array]:
    """Run an operator kernel over a rank-2 state batch in fixed chunks."""
    layout = (
        None
        if isinstance(states_2d, jax.core.Tracer)
        else getattr(states_2d, "sharding", None)
    )
    if (
        isinstance(layout, NamedSharding)
        and not layout.is_fully_replicated
        and layout.spec[0] is not None
        and not any(layout.spec[1:])
        and len(states_2d) > chunk_size
        and all(
            not isinstance(x, jax.Array)
            or (not isinstance(x, jax.core.Tracer) and x.sharding.is_fully_replicated)
            for x in jax.tree.leaves(operator)
        )
    ):
        return _stream_shards(operator, states_2d, chunk_size=chunk_size, layout=layout)
    return _stream(operator, states_2d, chunk_size=chunk_size)


@partial(jax.jit, static_argnames=("chunk_size", "layout"))
def _stream_shards(operator, states, *, chunk_size, layout):
    spec = P(layout.spec[0])

    def local(op, batch):
        return _stream(op, batch, chunk_size=chunk_size)

    return shard_map(
        local, mesh=layout.mesh, in_specs=(P(), spec), out_specs=(spec, spec)
    )(operator, states)


@partial(jax.jit, static_argnames=("chunk_size",))
def _stream(operator, states_2d, *, chunk_size):
    return stream_flattened_kernel(
        lambda chunk: operator._get_conn_padded_batch_kernel(chunk),
        states_2d,
        chunk_size=chunk_size,
        max_conn_size=int(operator.max_conn_size),
        matrix_element_dtype=operator.dtype,
    )


__all__ = ["direct_connected_components", "streamed_connected_components"]
