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


"""Resolve device tensor cache hits and evaluate missing local rows."""

from threading import RLock

import jax.numpy as jnp
import numpy as np

import jax

from .. import _cache as cache
from .kernels import _encode
from .kernels import _fill
from .kernels import _gather
from .kernels import _insert
from .kernels import _merge_remote
from .pages import _Page


def cached_map_device(keys, evaluate, *, token, columns=None, compact=False):
    """Reuse local tensor rows across batches and gather them on the requesting device."""
    device = next(iter(keys.devices()))
    # Each device serialises its evaluations. The shared cache lock also
    # orders cross-device page reads against eviction and buffer donation.
    with cache._lock:
        lock = cache._device_locks.setdefault(device, RLock())
    with lock, jax.default_device(device):
        unique, first, inverse = np.unique(
            np.asarray(keys), axis=0, return_index=True, return_inverse=True
        )
        identifiers = [(token, unique.dtype.str, tuple(row.tolist())) for row in unique]
        return _lookup(
            identifiers, unique, first, inverse, evaluate, columns, compact, device
        )


def _place(outputs, leaves, selected, inverse, columns, block):
    mapping = np.full(int(np.max(inverse)) + 1, -1, np.int32)
    mapping[selected] = np.arange(len(selected))
    positions = np.flatnonzero(mapping[inverse] >= 0).astype(np.int32)
    indices = mapping[inverse[positions]]
    capacity = 1 << (max(block, len(positions)) - 1).bit_length()
    padding = capacity - len(positions)
    positions = np.pad(positions, (0, padding), constant_values=len(inverse))
    indices = np.pad(indices, (0, padding))
    cols = (
        None
        if columns is None
        else columns[jnp.asarray(np.minimum(positions, len(inverse) - 1))]
    )
    return _fill(outputs, leaves, jnp.asarray(positions), jnp.asarray(indices), cols)


def _lookup(identifiers, unique, first, inverse, evaluate, columns, compact, device):
    missing, groups, fetched = [], {}, []
    prototype, outputs = None, None
    with cache._lock:
        for i, identifier in enumerate(identifiers):
            found = cache._device_index.get(identifier)
            if found is None:
                missing.append(i)
                cache._misses += 1
                continue
            page, slot = found
            prototype = page
            if not page.zero:
                positions, offsets = groups.setdefault(page.device, ([], []))
                positions.append(i)
                offsets.append(page.offset + slot * page.stride)
            page.keys.move_to_end(identifier)
            cache._device_entries.move_to_end(page.id)
            cache._hits += 1
            cache._remote_hits += int(page.device != device)
        # Enqueue reads before any writer can donate the arena. Kernel inputs
        # contain offsets, never a tuple describing the current page layout.
        for owner, (positions, offsets) in groups.items():
            cache._device_activity["gathers"] += 1
            arena = cache._device_arenas[owner]
            with jax.default_device(owner):
                if owner == device:
                    addresses = np.full(len(unique), len(arena.data), np.int32)
                    addresses[positions] = offsets
                    outputs = _gather(
                        arena.data,
                        jnp.asarray(addresses[inverse]),
                        columns,
                        spec=prototype.spec,
                    )
                else:
                    capacity = 1 << (max(len(offsets), 32) - 1).bit_length()
                    addresses = np.pad(
                        np.asarray(offsets, np.int32),
                        (0, capacity - len(offsets)),
                        constant_values=len(arena.data),
                    )
                    values = _gather(
                        arena.data, jnp.asarray(addresses), None, spec=prototype.spec
                    )
                    fetched.append((values, np.asarray(positions)))
                    cache._device_activity["remote_rows"] += len(positions)
                    cache._device_activity["remote_bytes"] += sum(
                        a.nbytes for a in values
                    )
    tree = prototype.tree if prototype is not None else None
    if outputs is None and prototype is not None:
        outputs = tuple(
            jnp.zeros(
                (len(inverse), *(shape[:-1] if columns is not None else shape)), dtype
            )
            for shape, dtype in prototype.spec
        )
    # Transfer only unique remote hits, then expand them on the destination.
    for values, selected in fetched:
        mapping = np.full(len(unique), -1, np.int32)
        mapping[selected] = np.arange(len(selected))
        outputs = _merge_remote(
            outputs,
            jax.device_put(values, device),
            jnp.asarray(mapping[inverse]),
            columns,
        )
    block = 128 if compact else 32
    for start in range(0, len(missing), block):
        selected = np.asarray(missing[start : start + block])
        padded = np.pad(selected, (0, block - len(selected)), mode="edge")
        leaves, tree = jax.tree_util.tree_flatten(
            evaluate(jnp.asarray(unique[padded]), jnp.asarray(first[padded]))
        )
        leaves = tuple(leaves)
        if outputs is None:
            outputs = tuple(
                jnp.zeros(
                    (
                        len(inverse),
                        *(a.shape[1:-1] if columns is not None else a.shape[1:]),
                    ),
                    a.dtype,
                )
                for a in leaves
            )
        outputs = _place(outputs, leaves, selected, inverse, columns, block)
        packed, flags = (
            _encode(leaves)
            if leaves
            else (jnp.zeros((block, 0), jnp.uint32), np.ones((block, 2), bool))
        )
        flags = np.asarray(flags)[: len(selected)]
        with cache._lock:
            cache._device_activity["miss_batches"] += 1
        for zero in (False, True):
            valid = np.flatnonzero(flags[:, 0] & (flags[:, 1] == zero))
            if len(valid):
                _store_rows(
                    identifiers,
                    selected,
                    leaves,
                    tree,
                    packed,
                    valid,
                    device,
                    unique.shape[-1],
                    block,
                    zero,
                )
    return jax.tree_util.tree_unflatten(tree, outputs)


def _store_rows(
    identifiers, selected, leaves, tree, packed, valid, device, key_width, block, zero
):
    candidate = _Page(leaves, tree, device, key_width, zero)
    updates = {}
    with cache._lock:
        page = None
        for offset in valid:
            identifier = identifiers[selected[offset]]
            if identifier in cache._device_index:
                continue
            if page is None:
                free = cache._device_free.get(candidate.format)
                page = next(reversed(free.values())) if free else None
                if page is None:
                    oldest = next(
                        (
                            p
                            for p in cache._device_entries.values()
                            if p.format == candidate.format
                        ),
                        None,
                    )
                    arena = cache._device_arenas.get(device)
                    full = arena is not None and not any(
                        size >= candidate.capacity * candidate.stride
                        for _, size in arena.free
                    )
                    if oldest is not None and (
                        full or cache._bytes + candidate.nbytes > cache._limit
                    ):
                        page = oldest
                    else:
                        page = candidate
                        if not page.allocate():
                            break
                remaining = page.capacity - len(page.keys) or page.capacity
            if len(page.keys) == page.capacity:
                old, slot = page.keys.popitem(last=False)
                del cache._device_index[old]
                cache._evictions += 1
            else:
                slot = len(page.keys)
            page.keys[identifier] = slot
            cache._device_index[identifier] = (page, slot)
            cache._device_entries.move_to_end(page.id)
            updates.setdefault(page.id, (page, {}))[1][slot] = offset
            remaining -= 1
            if len(page.keys) == page.capacity:
                free = cache._device_free.get(page.format)
                if free is not None:
                    free.pop(page.id, None)
                    if not free:
                        del cache._device_free[page.format]
                # Finish this miss block in the same replacement page. A new
                # allocation may be needed only when filling an empty page.
                if remaining == 0:
                    page = None
                    candidate = _Page(leaves, tree, device, key_width, zero)
        if zero:
            return
        offsets, indices = [], []
        for page, assignments in updates.values():
            if page.id in cache._device_entries:
                for slot, source in assignments.items():
                    offsets.append(page.offset + slot * page.stride)
                    indices.append(source)
        if offsets:
            arena = cache._device_arenas[device]
            offsets = np.pad(
                np.asarray(offsets, np.int32),
                (0, block - len(offsets)),
                constant_values=len(arena.data),
            )
            indices = np.pad(np.asarray(indices, np.int32), (0, block - len(indices)))
            arena.data = _insert(
                arena.data, jnp.asarray(offsets), packed, jnp.asarray(indices)
            )
            cache._device_activity["inserts"] += 1
