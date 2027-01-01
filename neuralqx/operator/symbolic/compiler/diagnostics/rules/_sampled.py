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


"""Bound the working set of sampled term validation independently of execution."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

# A single source row is the smallest unit the reference runner supports.
# Limit both the number of sources and the estimated output bytes of each call.
_MAX_BATCH_BYTES = 8 * 1024 * 1024
_MAX_SOURCES = 64


def sampled_rows(
    runner: Callable,
    samples: np.ndarray,
    *,
    branches: int,
    amplitude_dtype: Any,
    mapped: bool,
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    """Yield source blocks, candidate rows and validity masks in visit order.

    Each block has shapes (B, N), (B, K, N) and (B, K). A missing block
    denotes one failed source. Keep scalar control flow for global terms
    and retry an unsupported batch one source at a time. The consumer can
    stop at the branch limit without reporting failures beyond that limit.
    """
    if not branches or not len(samples):
        return
    row_bytes = samples.shape[-1] * samples.dtype.itemsize
    cost = row_bytes + branches * (row_bytes + np.dtype(amplitude_dtype).itemsize + 1)
    size = min(_MAX_SOURCES, max(1, _MAX_BATCH_BYTES // cost)) if mapped else 1
    batched = jax.vmap(runner) if size > 1 else None
    for start in range(0, len(samples), size):
        block = samples[start : start + size]
        if batched is not None and len(block) > 1:
            try:
                targets, _, valid = batched(jnp.asarray(block))
                targets, valid = jax.device_get((targets, valid))
            except Exception:
                # A failed trace, for example an unresolved symbol, cannot
                # establish which individual source evaluations would fail.
                batched = None
            else:
                yield block, targets, valid
                continue
        for row in block:
            try:
                targets, _, valid = runner(jnp.asarray(row))
                targets, valid = jax.device_get((targets, valid))
            except Exception:
                yield None
                continue
            yield row[None, :], np.asarray(targets).reshape(
                1, branches, -1
            ), np.asarray(valid).reshape(1, branches)
