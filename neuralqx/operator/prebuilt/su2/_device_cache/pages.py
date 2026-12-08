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


"""Allocate, reuse and evict pages in the device tensor cache."""

from collections import OrderedDict
from itertools import count

import jax.numpy as jnp
import numpy as np

import jax

from .. import _cache as cache

_page_ids = count()


def _words(spec):
    return sum((int(np.prod(shape)) * dtype.itemsize + 3) // 4 for shape, dtype in spec)


class _Arena:
    """A fixed-size device buffer whose free list is measured in 32-bit words."""

    def __init__(self, device):
        # Fixed storage makes kernel signatures independent of cache occupancy.
        # Reserve one third of the global budget for host keys and metadata.
        devices = max(jax.local_device_count(backend=device.platform), 1)
        words = min(cache._limit // (6 * devices), np.iinfo(np.int32).max // 2)
        self.nbytes = 512 + 4 * words
        self.data = None
        self.free = [(0, words)]
        self.pages = set()

    def allocate(self):
        if self.nbytes <= 512 or not cache._reserve(self.nbytes):
            return False
        self.data = jnp.zeros(self.free[0][1], jnp.uint32)
        cache._bytes += self.nbytes
        return True

    def take(self, words):
        for i, (offset, size) in enumerate(self.free):
            if size >= words:
                if size == words:
                    self.free.pop(i)
                else:
                    self.free[i] = (offset + words, size - words)
                return offset
        return None

    def release(self, offset, words):
        blocks = sorted((*self.free, (offset, words)))
        self.free = []
        for start, size in blocks:
            if self.free and self.free[-1][0] + self.free[-1][1] == start:
                old, length = self.free[-1]
                self.free[-1] = (old, length + size)
            else:
                self.free.append((start, size))


class _Page:
    """Group rows with a common tensor layout and track their slots in one arena."""

    def __init__(self, leaves, tree, device, key_width, zero=False):
        self.tree, self.device, self.zero = tree, device, zero
        self.spec = tuple((a.shape[1:], a.dtype) for a in leaves)
        self.format = (device, self.spec, tree, key_width, zero)
        # An exactly zero row needs an index entry so later lookups hit,
        # but its output can be reconstructed without allocating payload words.
        self.stride = 0 if zero else _words(self.spec)
        metadata = 1024 + 40 * key_width + 128 * len(leaves)
        rows = min(
            256,
            max((cache._limit // 3 - 1024) // metadata, 0),
            max(1, (1024**2 - 512) // (metadata + 4 * self.stride)),
        )
        self.capacity = 0 if not rows else 1 << (int(rows).bit_length() - 1)
        self.nbytes = 512 + self.capacity * metadata
        self.payload_bytes = self.capacity * self.stride * 4
        self.id = next(_page_ids)
        self.keys = OrderedDict()
        self.arena = None
        self.offset = 0

    def allocate(self):
        if not self.capacity:
            return False
        if self.stride:
            arena = cache._device_arenas.get(self.device)
            if arena is None:
                arena = _Arena(self.device)
                if not arena.allocate():
                    return False
                cache._device_arenas[self.device] = arena
            if self.capacity * self.stride > len(arena.data):
                return False
            self.arena = arena
        if not cache._reserve(self.nbytes, protected=self.arena):
            return False
        if self.arena is not None:
            self.offset = self.arena.take(self.capacity * self.stride)
            while self.offset is None:
                oldest = next(
                    (
                        p
                        for p in cache._device_entries.values()
                        if p.arena is self.arena
                    ),
                    None,
                )
                if oldest is None:
                    return False
                cache._device_entries.pop(oldest.id).evict()
                self.offset = self.arena.take(self.capacity * self.stride)
            self.arena.pages.add(self.id)
        cache._bytes += self.nbytes
        cache._device_entries[self.id] = self
        cache._device_free.setdefault(self.format, OrderedDict())[self.id] = self
        return True

    def evict(self):
        for identifier in self.keys:
            del cache._device_index[identifier]
        free = cache._device_free.get(self.format)
        if free is not None:
            free.pop(self.id, None)
            if not free:
                del cache._device_free[self.format]
        if self.arena is not None:
            self.arena.release(self.offset, self.capacity * self.stride)
            self.arena.pages.remove(self.id)
        cache._bytes -= self.nbytes
        cache._evictions += len(self.keys)
        cache._page_evictions += 1
