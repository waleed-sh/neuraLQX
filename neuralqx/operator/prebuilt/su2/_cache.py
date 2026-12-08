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


"""Bounded eager cache of parameter-independent local SU(2) tensors.

Integer spin and channel keys identify tensors independently of a sampled
configuration's wavefunction value. Traced or multi-device inputs evaluate
their rows directly in JAX.
"""

import zlib
from collections import OrderedDict
from threading import RLock

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.utils.errors import NeuralqxValueError

_lock = RLock()
_entries = OrderedDict()
_device_entries = OrderedDict()
_device_index = {}
_device_free = {}
_device_locks = {}
_device_arenas = {}
_page_evictions = 0
_remote_hits = 0
_device_activity = dict(
    gathers=0, inserts=0, miss_batches=0, remote_rows=0, remote_bytes=0
)
_limit = 256 * 1024**2
_bytes = 0
_hits = 0
_misses = 0
_evictions = 0


class _PackedArray:
    __slots__ = ("data", "dtype", "shape")

    def __init__(self, array):
        self.data = zlib.compress(array.tobytes(), level=1)
        self.dtype = array.dtype
        self.shape = array.shape

    @property
    def nbytes(self):
        return len(self.data)

    def __array__(self, dtype=None, copy=None):
        array = np.frombuffer(zlib.decompress(self.data), dtype=self.dtype).reshape(
            self.shape
        )
        if dtype is not None:
            array = array.astype(dtype, copy=False)
        return array.copy() if copy else array


def configure_tensor_cache(*, max_bytes=256 * 1024**2):
    """Set the process-wide budget for reusing local SU(2) tensor rows.

    Each call releases existing entries and resets the counters. The budget
    covers host and device storage, including an allowance for index and
    entry metadata. Eager calculations on one device can reuse these rows
    across operator evaluations.

    Args:
        max_bytes: Nonnegative integer budget in bytes. Zero disables reuse.
            The default is 256 MiB.

    Raises:
        ValueError: The budget is negative or is not an integer byte count.
    """
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise NeuralqxValueError("max_bytes must be a nonnegative integer.")
    global _limit
    with _lock:
        _limit = max_bytes
        clear_tensor_cache()


def clear_tensor_cache():
    """Release host entries and device pages and reset the cache statistics.

    The configured byte budget is retained. The next eligible evaluation
    repopulates the cache as it encounters local spin and channel labels.
    """
    global _bytes, _hits, _misses, _evictions, _page_evictions, _remote_hits
    with _lock:
        _entries.clear()
        _device_entries.clear()
        _device_index.clear()
        _device_free.clear()
        _device_arenas.clear()
        _bytes = _hits = _misses = _evictions = 0
        _page_evictions = 0
        _remote_hits = 0
        _device_activity.update(dict.fromkeys(_device_activity, 0))


def tensor_cache_info():
    """Read the occupancy and activity of the process-wide SU(2) tensor cache.

    Returns:
        A dictionary of integer counts. `entries`, `bytes` and `max_bytes`
        give the current entry count, accounted storage and budget. `hits`,
        `misses` and `evictions` count local tensor keys since the last reset.
        `device_pages`, `device_bytes` and the payload byte counts describe
        device storage. `zero_entries` counts device keys with zero-valued
        rows. The remaining counters record page evictions, device gathers,
        inserts, miss batches and transfers from other devices.
    """
    with _lock:
        return dict(
            entries=len(_entries) + len(_device_index),
            bytes=_bytes,
            max_bytes=_limit,
            hits=_hits,
            misses=_misses,
            evictions=_evictions,
            device_bytes=sum(t.nbytes for t in _device_entries.values())
            + sum(a.nbytes for a in _device_arenas.values()),
            device_pages=len(_device_entries),
            page_evictions=_page_evictions,
            remote_hits=_remote_hits,
            zero_entries=sum(len(p.keys) for p in _device_entries.values() if p.zero),
            device_payload_bytes=sum(a.data.nbytes for a in _device_arenas.values()),
            device_used_payload_bytes=sum(
                p.payload_bytes for p in _device_entries.values()
            ),
            **{f"device_{key}": value for key, value in _device_activity.items()},
        )


def _reserve(size, protected=None):
    global _bytes, _evictions
    while _bytes + size > _limit:
        if _entries:
            _, (_, old_size) = _entries.popitem(last=False)
            _bytes -= old_size
            _evictions += 1
            continue
        candidate = next(
            (key for key in _device_entries if key != protected),
            None,
        )
        if candidate is None:
            empty = next(
                (
                    d
                    for d, a in _device_arenas.items()
                    if not a.pages and a is not protected
                ),
                None,
            )
            if empty is None:
                return False
            _bytes -= _device_arenas.pop(empty).nbytes
            continue
        _device_entries.pop(candidate).evict()
    return True


def cached_map(keys, evaluate, *, token, compress=False, columns=None):
    """Evaluate local rows, reusing numeric tensors across batches and steps.

    `evaluate(rows, source_indices)` returns a pytree with a leading row
    dimension. `token` must include every physical and numerical setting
    that affects the result. Misses use blocks of 32 rows, or 128 for the
    compact device-cache path, so their shapes can reuse compiled kernels.
    """
    # Content-based lookup reads integer keys on the host. Traced inputs
    # and sharded batches must follow the pure array evaluator.
    if (
        _limit == 0
        or isinstance(keys, jax.core.Tracer)
        or len(keys.devices()) != 1
        or len(keys) == 0
    ):
        result = evaluate(keys, jnp.arange(len(keys)))
        if columns is not None:
            result = jax.tree_util.tree_map(
                lambda a: jnp.take_along_axis(
                    a,
                    jnp.asarray(columns).reshape((len(keys), *((1,) * (a.ndim - 1)))),
                    axis=-1,
                )[..., 0],
                result,
            )
        return result
    if next(iter(keys.devices())).platform == "gpu":
        from ._device_cache import cached_map_device

        return cached_map_device(
            keys, evaluate, token=token, columns=columns, compact=compress
        )
    global _bytes, _hits, _misses, _evictions
    # Transfer only short integer local keys, never global connected states.
    unique, first, inverse = np.unique(
        np.asarray(keys), axis=0, return_index=True, return_inverse=True
    )
    identifiers = [(token, unique.dtype.str, tuple(row.tolist())) for row in unique]
    with _lock:
        found = [None] * len(unique)
        missing = []
        for i, key in enumerate(identifiers):
            if key in _entries:
                found[i] = _entries[key][0]
                _entries.move_to_end(key)
                _hits += 1
            else:
                missing.append(i)
                _misses += 1
        if missing:
            # Bound transient batches too, even when the cache budget is tiny.
            for start in range(0, len(missing), 32):
                selected = np.asarray(missing[start : start + 32])
                capacity = 32
                padded = np.pad(selected, (0, capacity - len(selected)), mode="edge")
                result = evaluate(
                    jnp.asarray(unique[padded]), jnp.asarray(first[padded])
                )
                leaves, tree = jax.tree_util.tree_flatten(result)
                leaves = [np.asarray(a) for a in leaves]
                for offset, i in enumerate(selected):
                    row = tuple(np.array(a[offset], copy=True) for a in leaves)
                    item = (row, tree)
                    found[i] = item
                    # Failed solves remain visible and are never cached.
                    if not all(np.isfinite(a).all() for a in row):
                        continue
                    stored = tuple(_PackedArray(a) for a in row) if compress else row
                    size = (
                        1024
                        + 128 * len(stored)
                        + sum(a.nbytes for a in stored)
                        + 40 * len(unique[i])
                    )
                    if size > _limit:
                        continue
                    if not _reserve(size):
                        continue
                    _entries[identifiers[i]] = ((stored, tree), size)
                    _bytes += size
        tree = found[0][1]
        device = next(iter(keys.devices()))
        arrays = []
        selected_columns = None if columns is None else np.asarray(columns)
        for i in range(len(found[0][0])):
            decoded = [np.asarray(item[0][i]) for item in found]
            if selected_columns is None:
                result = np.stack(decoded)[inverse]
            else:
                # Keep complete blocks in the cache, but transfer only the
                # source-intertwiner columns requested by this sample batch.
                result = np.stack(
                    [
                        decoded[row][..., column]
                        for row, column in zip(inverse, selected_columns, strict=True)
                    ]
                )
            arrays.append(jax.device_put(result, device))
        return jax.tree_util.tree_unflatten(tree, arrays)
