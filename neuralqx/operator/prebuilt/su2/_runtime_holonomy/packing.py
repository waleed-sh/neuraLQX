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


"""Pack the weighted nonzero connections of multiple sector-backed constraint loops."""

from __future__ import annotations

from functools import partial

import jax.numpy as jnp
import numpy as np

import jax


@partial(jax.jit, static_argnames=("capacity",))
def _pack_loop_connections(connected, values, owners, *, capacity):
    xp, mels, rows = map(jnp.concatenate, (connected, values, owners))
    indices = jnp.nonzero(mels != 0, size=capacity, fill_value=0)[0]
    actual = jnp.count_nonzero(mels)
    mask = jnp.arange(capacity) < actual
    return xp[indices], jnp.where(mask, mels[indices], 0), rows[indices]


def _use_fused_preparation(states):
    # Cached vertex factors leave only local gathers and small contractions.
    # Fuse CPU blocks large enough to amortize compilation across their rows.
    # Small CPU buckets retain shared local kernels as sample diversity falls.
    platform = next(iter(states.devices())).platform
    return platform == "gpu" or (platform == "cpu" and len(states) >= 128)


@partial(jax.jit, static_argnames=("capacity",))
def _scaled_pack(
    kernel, states, labels, amplitudes, count, coefficient, weight, *, capacity
):
    xp, mels, rows = kernel._pack(states, labels, amplitudes, count, capacity=capacity)
    return xp, coefficient * weight * mels, rows


def _cached_compact_connections(
    states, kernels, factors, coefficient, weights, *, max_work_bytes=64 * 1024**2
):
    connected, values, owners, total = [], [], [], 0
    start = 0
    while start < len(kernels):
        stop = start + 1
        work = len(states) * kernels[start].capacity * 8
        while (
            stop < len(kernels)
            and work + len(states) * kernels[stop].capacity * 8 <= max_work_bytes
        ):
            work += len(states) * kernels[stop].capacity * 8
            stop += 1
        prepared = [
            kernel.cached_amplitudes(states, value)
            for kernel, value in zip(
                kernels[start:stop], factors[start:stop], strict=True
            )
        ]
        # Batch count reads without retaining every dense loop product on large
        # graphs. A small vertex needs only one synchronization for all loops.
        counts = np.asarray(jnp.stack([row[2] for row in prepared]))
        for kernel, (labels, amplitudes, count), count_host, weight in zip(
            kernels[start:stop], prepared, counts, weights[start:stop], strict=True
        ):
            capacity = 1 << (max(int(count_host), 1) - 1).bit_length()
            xp, mels, rows = _scaled_pack(
                kernel,
                states,
                labels,
                amplitudes,
                count,
                coefficient,
                weight,
                capacity=capacity,
            )
            connected.append(xp)
            values.append(mels)
            owners.append(rows)
        total += int(counts.sum())
        start = stop
    capacity = 1 << (max(total, 1) - 1).bit_length()
    return _pack_loop_connections(
        tuple(connected), tuple(values), tuple(owners), capacity=capacity
    )
