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


"""Count nonzero table entries and reconstruct just the selected target configurations."""

from __future__ import annotations

from functools import lru_cache
from functools import partial

import jax.numpy as jnp

import jax


@jax.jit
def table_amplitudes(kernels, states, coefficient, weights):
    """Compute only scalar amplitudes before choosing the packed capacity."""
    values = jnp.concatenate(
        [
            coefficient * weight * jax.vmap(kernel.amplitudes)(states)
            for kernel, weight in zip(kernels, weights, strict=True)
        ],
        axis=1,
    )
    return values, jnp.count_nonzero(values)


@partial(jax.jit, static_argnames=("capacity",))
def _pack_table_connections_unrolled(kernels, states, values, count, *, capacity):
    """Gather full configurations only for exact nonzeros in the original row order."""
    indices = jnp.nonzero(values.reshape(-1) != 0, size=capacity, fill_value=0)[0]
    owners, columns = indices // values.shape[1], indices % values.shape[1]
    source = states[owners]
    targets = source
    offset = 0
    for kernel in kernels:
        choices = jnp.clip(columns - offset, 0, kernel.capacity - 1)
        selected = kernel.selected_targets(source, choices)
        belongs = (columns >= offset) & (columns < offset + kernel.capacity)
        targets = jnp.where(belongs[:, None], selected, targets)
        offset += kernel.capacity
    active = jnp.arange(capacity) < count
    mels = jnp.where(active, values.reshape(-1)[indices], 0)
    return jnp.where(active[:, None], targets, source), mels, owners


@partial(jax.jit, static_argnames=("capacity", "cutoff"))
def _pack_uniform_table_connections(data, states, values, count, *, capacity, cutoff):
    """Share one packing executable across loops with the same tensor shapes."""
    indices = jnp.nonzero(values.reshape(-1) != 0, size=capacity, fill_value=0)[0]
    owners, columns = indices // values.shape[1], indices % values.shape[1]
    source = states[owners]
    width = data[0][-1].shape[0]
    kernel_ids, choices = columns // width, columns % width

    # Choose the loop before reconstructing targets. Graph site indices are
    # device operands, so a different vertex does not trigger compilation of
    # the entire packing program. All work remains local to the sample shard.
    edges = jnp.stack([d[0][0] for d in data])[kernel_ids]
    old_spins = jnp.take_along_axis(source, edges, axis=1)
    shifts = (
        1 - 2 * old_spins
        if cutoff == 1
        else jnp.stack([d[2] for d in data])[kernel_ids, choices]
    )
    spins = jnp.clip(old_spins + shifts, 0, cutoff)
    rows = jnp.arange(capacity)[:, None]
    targets = source.at[rows, edges].set(spins)
    selected = jnp.stack([d[3] for d in data])[kernel_ids, choices]
    for v in range(len(data[0][0][1])):
        local = jnp.stack([d[0][1][v] for d in data])[kernel_ids]
        sites = jnp.stack([d[0][2][v] for d in data])[kernel_ids]
        channels = jnp.stack([d[1][v] for d in data])
        powers = jnp.asarray(
            [(cutoff + 1) ** i for i in range(local.shape[1] - 1, -1, -1)], jnp.int32
        )
        sector = jnp.take_along_axis(targets, local, axis=1) @ powers
        labels = channels[kernel_ids, sector, selected[:, v]]
        targets = targets.at[rows, sites].set(labels)
    active = jnp.arange(capacity) < count
    mels = jnp.where(active, values.reshape(-1)[indices], 0)
    return jnp.where(active[:, None], targets, source), mels, owners


def _uniform_data(kernels):
    def signature(kernel):
        return (
            kernel.cutoff,
            tuple(len(edges) for edges in kernel.vertex_edges),
            tuple(len(sites) for sites in kernel.channel_sites),
            tuple(channels.shape for channels in kernel.channels),
            kernel.shifts.shape,
            kernel.choices.shape,
        )

    if kernels and all(k.target_layout for k in kernels):
        shape = signature(kernels[0])
        if all(signature(k) == shape for k in kernels[1:]):
            data = tuple(
                (k.target_layout, k.channels, k.shifts, k.choices) for k in kernels
            )
            return data
    return None


def pack_table_connections(kernels, states, values, count, *, capacity):
    """Pack exact nonzeros, retaining row order, duplicates and valid padding."""
    data = _uniform_data(kernels)
    if data is not None:
        return _pack_uniform_table_connections(
            data, states, values, count, capacity=capacity, cutoff=kernels[0].cutoff
        )
    # Heterogeneous loop lengths or valences retain the existing evaluator.
    return _pack_table_connections_unrolled(
        kernels, states, values, count, capacity=capacity
    )


def _count_table(kernels, coefficient, weights, states):
    return table_amplitudes(kernels, states, coefficient, weights)


@lru_cache(maxsize=32)
def _uniform_packer(cutoff):
    return partial(_pack_uniform_table_connections, cutoff=cutoff)


def _use_compact_table(kernels, rows):
    return rows * sum(k.capacity for k in kernels) >= 512


def compact_table_kernels(kernels, coefficient, weights, rows):
    """Bind array inputs separately from the static table layout."""
    if not _use_compact_table(kernels, rows):
        return None
    count = jax.tree_util.Partial(_count_table, kernels, coefficient, weights)
    data = _uniform_data(kernels)
    if data is None:
        return count, jax.tree_util.Partial(_pack_table_connections_unrolled, kernels)
    return count, jax.tree_util.Partial(_uniform_packer(kernels[0].cutoff), data)


def compact_table_connections(kernels, states, coefficient, weights):
    # Tiny rows use the original padded path without an extra count transfer.
    if not _use_compact_table(kernels, len(states)):
        return None
    values, count = table_amplitudes(kernels, states, coefficient, weights)
    capacity = 1 << (max(int(count), 1) - 1).bit_length()
    return pack_table_connections(kernels, states, values, count, capacity=capacity)
