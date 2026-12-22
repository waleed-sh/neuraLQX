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


"""Prepare sample-local operator connectivity and place per-device results."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from threading import RLock

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.utils.errors import NeuralqxValueError

_operators = OrderedDict()
_operator_lock = RLock()
_executors = {}


def _device_executor(size):
    with _operator_lock:
        if size not in _executors:
            _executors[size] = ThreadPoolExecutor(
                max_workers=size, thread_name_prefix="nqx-connections"
            )
        return _executors[size]


def _parallel_preparation(shards):
    return len(shards) > 1 and all(s.device.platform == "gpu" for s in shards)


def sample_layout(samples, *, allow_replicas=False):
    if isinstance(samples, jax.core.Tracer) or not isinstance(samples, jax.Array):
        return None
    layout = samples.sharding
    if not isinstance(layout, NamedSharding):
        return None
    if layout.is_fully_replicated:
        return layout if allow_replicas else None
    if not layout.spec or layout.spec[0] is None or any(layout.spec[1:]):
        return None
    axes = layout.spec[0] if isinstance(layout.spec[0], tuple) else (layout.spec[0],)
    if (
        not allow_replicas
        and np.prod([layout.mesh.shape[name] for name in axes]) != layout.mesh.size
    ):
        return None
    return layout


def local_model_layout(samples, variables):
    layout = sample_layout(samples)
    if layout is None:
        return None
    for leaf in jax.tree_util.tree_leaves(variables):
        if isinstance(leaf, jax.core.Tracer):
            return None
        if isinstance(leaf, jax.Array) and len(leaf.devices()) > 1:
            if not leaf.sharding.is_fully_replicated:
                return None
    return layout


def _on_device(operator, device):
    key = (id(operator), device)
    with _operator_lock:
        found = _operators.get(key)
        if found is not None and found[0] is operator:
            _operators.move_to_end(key)
            return found[1]

        def local_leaf(value):
            if isinstance(value, jax.Array) and not value.is_fully_addressable:
                if not value.sharding.is_fully_replicated:
                    raise NeuralqxValueError(
                        "Sample-local connection preparation requires replicated operator arrays."
                    )
                # Restored coefficients may be globally replicated. Use their
                # local replica without requesting data from another process.
                for shard in value.addressable_shards:
                    if shard.device == device:
                        return shard.data
                value = value.addressable_shards[0].data
            return jax.device_put(value, device)

        placed = jax.tree.map(local_leaf, operator)
        _operators[key] = (operator, placed)
        while len(_operators) > 32:
            _operators.popitem(last=False)
        return placed


@partial(jax.jit, static_argnames=("capacity",))
def _pad_connections(targets, amplitudes, owners, offset, *, capacity):
    padding = capacity - len(amplitudes)
    return (
        jnp.pad(targets, ((0, padding), (0, 0))),
        jnp.pad(amplitudes, (0, padding)),
        jnp.pad(owners, (0, padding)) + offset,
    )


def prepare_sharded_connections(
    operator, samples, prepare, *, padded_only=False, **kwargs
):
    """Prepare sample-local connections, sharing rows between local replicas.

    Set `padded_only` when the producer has a fixed row width on every rank.
    In this case placement needs neither owner offsets nor a capacity reduction.
    Native compact producers may return different lengths on different shards.
    """
    layout = sample_layout(samples, allow_replicas=True)
    if layout is None:
        return None
    shards = samples.addressable_shards
    if not shards:
        return None

    def local(shard):
        # Each operator sees a genuine single-device array. Native compact
        # producers can reuse their caches without gathering other samples.
        with jax.default_device(shard.device):
            parent = _on_device(operator, shard.device)
            targets, amplitudes, owners = prepare(parent, shard.data, **kwargs)
            if owners is None and not padded_only:
                width = amplitudes.shape[-1]
                owners = jnp.repeat(jnp.arange(len(shard.data)), width)
                targets = targets.reshape((-1, samples.shape[-1]))
                amplitudes = amplitudes.reshape(-1)
            return shard, targets, amplitudes, owners

    # Tensor workers share configurations. Prepare each local sample slice
    # once, then copy its connectivity to the other local replicas. No model
    # parameters are gathered or evaluated on a single tensor worker.
    def index_key(shard):
        return tuple((index.start, index.stop, index.step) for index in shard.index)

    leaders = {}
    for shard in shards:
        leaders.setdefault(index_key(shard), shard)
    unique_shards = list(leaders.values())
    if _parallel_preparation(unique_shards):
        rows = list(_device_executor(len(unique_shards)).map(local, unique_shards))
    else:
        rows = [local(s) for s in unique_shards]
    output_layout = NamedSharding(
        layout.mesh, P(layout.spec[0]) if layout.spec else P()
    )
    if padded_only:
        # The operator defines the global width. Never branch on a host's
        # observed density, which could desynchronise distributed execution.
        prepared = {index_key(s): (x, m) for s, x, m, _ in rows}

        def assemble(i):
            arrays = [
                jax.device_put(prepared[index_key(s)][i], s.device) for s in shards
            ]
            return jax.make_array_from_single_device_arrays(
                (samples.shape[0], *arrays[0].shape[1:]), output_layout, arrays
            )

        return assemble(0), assemble(1), None

    local_capacity = max(len(row[2]) for row in rows)
    partitions = samples.shape[0] // shards[0].data.shape[0]
    capacity = local_capacity
    if not samples.is_fully_addressable:
        # Only a capacity is reduced across hosts. Connections never cross the
        # process boundary, even when sparsity differs between sample shards.
        counts = jax.make_array_from_single_device_arrays(
            (partitions,),
            output_layout,
            [
                jax.device_put(np.array([local_capacity], np.int64), s.device)
                for s in shards
            ],
        )
        capacity = int(jnp.max(counts))
    prepared = {}
    for shard, targets, amplitudes, owners in rows:
        with jax.default_device(shard.device):
            padded = _pad_connections(
                targets,
                amplitudes,
                owners,
                shard.index[0].start or 0,
                capacity=capacity,
            )
        prepared[index_key(shard)] = padded
    buffers = [[], [], []]
    for shard in shards:
        for result, array in zip(buffers, prepared[index_key(shard)], strict=True):
            result.append(jax.device_put(array, shard.device))
    return tuple(
        jax.make_array_from_single_device_arrays(
            (capacity * partitions, *arrays[0].shape[1:]), output_layout, arrays
        )
        for arrays in buffers
    )
