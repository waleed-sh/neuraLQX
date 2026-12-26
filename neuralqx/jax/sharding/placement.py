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


"""Placement for data shared by the workers of a simulation."""

from __future__ import annotations

import weakref
from collections import OrderedDict
from functools import lru_cache
from threading import RLock

import numpy as np

import jax
from jax.sharding import Mesh
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.config import config
from neuralqx.jax.tensor_parallel import network_sharding_enabled
from neuralqx.jax.tensor_parallel import tensor_mesh

from .arrays import place_global_array


@lru_cache(maxsize=32)
def _work_layout(devices, axis):
    return NamedSharding(Mesh(np.asarray(devices, dtype=object), (axis,)), P())


def replica_layout():
    """Resolve the shared data layout, independently of the current phase's batch split."""
    if jax.device_count() == 1:
        return None
    if network_sharding_enabled():
        return NamedSharding(tensor_mesh(), P())
    if config.get("sample_sharding_enabled"):
        axis = config.get("mesh_sample_axis_name")
    elif config.get("operator_sharding_enabled"):
        axis = config.get("mesh_operator_axis_name")
    else:
        return None
    # The sample and operator planners reshape the same ordered device set.
    # A fully replicated input is already valid for either work partition.
    return _work_layout(tuple(jax.devices()), str(axis))


def model_layout():
    """Only distribute a forward pass when the model or its batch is partitioned."""
    if jax.device_count() == 1:
        return None
    if (
        network_sharding_enabled()
        or config.get("sample_sharding_enabled")
        or jax.process_count() > 1
    ):
        return replica_layout()
    return None


def replicas_for(array):
    """Resolve the actual mesh for an explicitly placed batch or a per-call override."""
    if isinstance(array, jax.Array) and not isinstance(array, jax.core.Tracer):
        layout = array.sharding
        if isinstance(layout, NamedSharding) and layout.mesh.size > 1:
            return NamedSharding(layout.mesh, P())
    return None


def _place(value, layout):
    if isinstance(value, jax.ShapeDtypeStruct):
        if value.sharding is None:
            return jax.ShapeDtypeStruct(
                value.shape, value.dtype, sharding=layout, weak_type=value.weak_type
            )
    elif isinstance(value, np.ndarray):
        if layout.is_fully_addressable:
            return jax.device_put(value, layout)
        return jax.make_array_from_callback(value.shape, layout, lambda i: value[i])
    elif isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
        # A caller's explicit layout and tensor-partitioned weights take precedence.
        if not value.committed:
            return place_global_array(value, layout)
    return value


def _map_unplaced(tree, layout, place):
    if layout is None or tree is None:
        return tree
    leaves, structure = jax.tree.flatten(tree)
    placed = [place(x, layout) for x in leaves]
    if all(x is y for x, y in zip(leaves, placed, strict=True)):
        return tree
    return structure.unflatten(placed)


def place_shared(tree, layout):
    """Place a state's own data once without changing the container on a no-op."""
    return _map_unplaced(tree, layout, _place)


# Operators may be shared by several states or rebuilt with new JAX leaves.
# Never retain an operator, a donated input buffer, or an active JAX trace.
_copies = OrderedDict()
_lock = RLock()


def cached_array(value, layout, transform):
    """Reuse a transformation of an immutable array while its source is alive."""
    if (
        not isinstance(value, jax.Array)
        or isinstance(value, jax.core.Tracer)
        or value.is_deleted()
    ):
        return transform(value, layout)
    key = (id(value), layout, transform)
    with _lock:
        item = _copies.get(key)
        if (
            item is not None
            and item[0]() is value
            and not any(x.is_deleted() for x in item[2])
        ):
            _copies.move_to_end(key)
            return item[1]

    result = transform(value, layout)
    return _remember(value, layout, transform, result)


def _remember(value, layout, transform, result):
    key = (id(value), layout, transform)
    arrays = jax.tree.leaves(result)
    if any(x is value or isinstance(x, jax.core.Tracer) for x in arrays):
        return result

    def forget(ref):
        with _lock:
            entry = _copies.get(key)
            if entry is not None and entry[0] is ref:
                del _copies[key]

    with _lock:
        _copies[key] = (weakref.ref(value, forget), result, arrays)
        if len(_copies) > 512:
            _copies.popitem(last=False)
    return result


def shared_operand(value, layout):
    """Stage an immutable operator leaf on the consuming mesh, never caching mutable input."""
    if isinstance(value, jax.Array) and not isinstance(value, jax.core.Tracer):
        if value.committed and not isinstance(
            value.sharding, jax.sharding.SingleDeviceSharding
        ):
            return value
        return cached_array(value, layout, place_global_array)
    return _place(value, layout)


def place_operands(tree, layout):
    """Prepare reusable external inputs outside a compiled kernel."""
    return _map_unplaced(tree, layout, shared_operand)


def local_model_view(tree, workers):
    """Reuse an existing worker replica for unpartitioned phases on one host.

    Keep the distributed update available to the next operator evaluation.
    A new wrapper on the same device borrows the buffer without retaining
    the array owned by the worker through its cached addressable shards.
    """

    def local(value, layout):
        if isinstance(value, (np.ndarray, jax.ShapeDtypeStruct)):
            return _place(
                value, jax.sharding.SingleDeviceSharding(layout.mesh.devices.flat[0])
            )
        if not isinstance(value, jax.Array) or isinstance(value, jax.core.Tracer):
            return value
        if not value.committed:
            return jax.device_put(value, layout.mesh.devices.flat[0])
        if value.sharding != layout:
            return value
        shard = value.addressable_data(0)
        view = jax.device_put(shard, shard.device)
        if view is not shard:
            _remember(view, layout, place_global_array, value)
        return view

    return _map_unplaced(tree, workers, local)


# A compiled operator can contain thousands of arrays shared among many
# terms. Reuse its immutable reconstructed tree, not only individual leaves.
_operator_copies = OrderedDict()


def place_operator(operator, layout):
    if layout is None:
        return operator
    key = (id(operator), layout)
    with _lock:
        item = _operator_copies.get(key)
        if item is not None and item[0]() is operator:
            _operator_copies.move_to_end(key)
            return item[1]

    leaves, structure = jax.tree.flatten(operator)
    placed = [shared_operand(x, layout) for x in leaves]
    if all(x is y for x, y in zip(leaves, placed, strict=True)):
        return operator
    result = structure.unflatten(placed)
    if any(isinstance(x, (jax.core.Tracer, np.ndarray)) for x in leaves + placed):
        return result

    def forget(ref):
        with _lock:
            item = _operator_copies.get(key)
            if item is not None and item[0] is ref:
                del _operator_copies[key]

    with _lock:
        _operator_copies[key] = (weakref.ref(operator, forget), result)
        if len(_operator_copies) > 128:
            _operator_copies.popitem(last=False)
    return result
