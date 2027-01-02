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

"""Recognise bounded static index maps on an unpartitioned vector axis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

import jax

_MAX_CELLS = 65_536
# Only a rotation needs a concatenation. Keep that extra live vector
# small even when each configuration is mapped over a large chain batch.
_MAX_ROTATED_LANES = 64


@dataclass(frozen=True)
class Access:
    """A forward slice with optional reversal, rotation and uniform repetition.

    Slice bounds are nonnegative and exclusive at the upper end. Reversal
    precedes rotation. The resulting block may be copied as a whole or each
    entry repeated, without constructing a dynamic index vector.
    """

    start: int
    stop: int
    stride: int = 1
    reverse: bool = False
    rotate: int = 0
    repeats: int = 1
    copies: int = 1

    def use_view(self, *, guarded: bool = False) -> bool:
        """Prefer indexing when a rotation risks a second live sample buffer.

        Long concatenations and operands crossing conditional regions may
        materialise a full intermediate. The cap applies to the expanded
        lane count, including repeated blocks, and only to rotations.
        """
        return not self.rotate or (
            not guarded and self.stop * self.repeats * self.copies <= _MAX_ROTATED_LANES
        )

    def read(self, source: Any) -> Any:
        """Select a vector with slices and broadcasts on its local axis."""
        values = jax.lax.slice_in_dim(source, self.start, self.stop, self.stride)
        if self.reverse:
            values = jax.lax.rev(values, (0,))
        if self.rotate:
            values = jnp.concatenate((values[self.rotate :], values[: self.rotate]))
        if self.repeats > 1:
            values = jnp.broadcast_to(
                values[:, None], (len(values), self.repeats)
            ).reshape(-1)
        if self.copies > 1:
            values = jnp.broadcast_to(values, (self.copies, len(values))).reshape(-1)
        return values


def access_pattern(indices: np.ndarray, size: int) -> Access | None:
    """Recognise a complete static vector, never a sampled prefix.

    Infer a common run length and an optional repeated block. Validate both
    against every supplied index before reducing to a single progression.
    Irregular bindings, invalid coordinates and oversized maps use indexing.
    """
    if (
        indices.ndim != 1
        or indices.dtype.kind not in "iu"
        or not 0 < len(indices) <= _MAX_CELLS
    ):
        return None
    ids = np.asarray(indices, dtype=np.int64)
    if ids.min() < 0 or ids.max() >= size:
        return None
    changes = np.flatnonzero(ids != ids[0])
    if not len(changes):
        return Access(int(ids[0]), int(ids[0]) + 1, repeats=len(ids))
    repeats = int(changes[0])
    if repeats > 1:
        if len(ids) % repeats or not np.all(
            ids.reshape(-1, repeats) == ids[::repeats, None]
        ):
            return None
        ids = ids[::repeats]
    copies = 1
    starts = np.flatnonzero(ids[1:] == ids[0])
    if len(starts):
        length = int(starts[0]) + 1
        if len(ids) % length or not np.all(ids.reshape(-1, length) == ids[:length]):
            return None
        copies = len(ids) // length
        ids = ids[:length]
    delta = np.diff(ids)
    step = int(delta[0])
    if np.all(delta == step):
        lo, hi = sorted((int(ids[0]), int(ids[-1])))
        return Access(lo, hi + 1, abs(step), step < 0, repeats=repeats, copies=copies)
    if len(ids) == size:
        for sign in (1, -1):
            if np.all((delta - sign) % size == 0):
                offset = int(ids[0]) if sign == 1 else size - 1 - int(ids[0])
                return Access(0, size, 1, sign < 0, offset, repeats, copies)
    return None


def local_axis(source: Any, axis: int = 0) -> bool:
    """Check a nonnegative axis for explicit partitioning at trace time.

    Trailing axes omitted from a partition specification are replicated.
    """
    spec = getattr(getattr(jax.typeof(source), "sharding", None), "spec", ())
    return not spec or axis >= len(spec) or spec[axis] is None
