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


def invalid_sites(hilbert, local_states, rows: np.ndarray) -> np.ndarray:
    """Return one illegal-label mask per target without expanding local grids.

    Use the same host domain descriptions and floating-point membership rule
    as single-row validation. Mixed integer/real inputs and wide unsigned
    offsets retain the scalar check where narrowing would change equality.
    """
    from neuralqx.hilbert.local.range import _float_grid_contains
    from neuralqx.operator.symbolic._hilbert import domain_descriptor
    from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
        illegal_local_state_positions,
    )

    invalid = np.zeros(rows.shape, dtype=bool)

    def scalar():
        for i, row in enumerate(rows):
            sites = illegal_local_state_positions(row, local_states, hilbert=hilbert)
            invalid[i, :] = False
            invalid[i, list(sites)] = True
        return invalid

    spaces = getattr(hilbert, "local_spaces", None)
    if spaces is None:
        return scalar() if local_states is not None else invalid

    # Reuse the domain description of repeated local spaces within this
    # block. Never retain a constraint result or a sampled state across calls.
    domains = {}
    for site, (space, values) in enumerate(zip(spaces, rows.T, strict=False)):
        key = id(space)
        if key not in domains:
            domains[key] = domain_descriptor(space)
        domain = domains[key]
        if domain[0] == "explicit":
            basis = np.asarray(domain[1])
            if basis.size <= 16:
                valid = np.any(values[:, None] == basis, axis=1)
            else:
                valid = np.isin(values, basis)
        elif not np.issubdtype(space.dtype, np.integer):
            with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
                valid = _float_grid_contains(space, values, xp=np)
        else:
            _, start, step, count = domain
            end = start + step * (count - 1)
            low, high = sorted((start, end))
            if (
                values.dtype.kind not in "iu"
                or not np.can_cast(values.dtype, np.int64)
                or low < -(1 << 63)
                or high >= 1 << 63
                or abs(step) >= 1 << 63
            ):
                return scalar()
            # Compare remainders without subtracting opposite signed endpoints.
            integers = values.astype(np.int64, copy=False)
            valid = (integers >= low) & (integers <= high)
            if abs(step) != 1:
                valid &= integers % abs(step) == start % abs(step)
        invalid[:, site] = ~valid
    return invalid


def constraint_failures(hilbert, rows: np.ndarray) -> np.ndarray:
    """Batch exact integer equalities and preserve custom single-row calls."""
    from neuralqx.hilbert.constraint.identity import IdentityConstraint
    from neuralqx.hilbert.constraint.linear import LinearConstraint
    from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
        evaluate_constraint_accepts_state,
    )

    constraint = getattr(hilbert, "constraint", None)
    if constraint is None or type(constraint) is IdentityConstraint:
        return np.zeros(len(rows), dtype=bool)
    if (
        type(constraint) is LinearConstraint
        and rows.dtype.kind == "i"
        and constraint.atol == 0
        and all(np.asarray(row).dtype.kind == "i" for row in constraint.weights)
        and np.asarray(constraint.targets).dtype.kind == "i"
    ):
        try:
            accepted = np.asarray(constraint(rows))
        except Exception:
            pass
        else:
            if accepted.shape == (len(rows),):
                return ~accepted
    return np.fromiter(
        (evaluate_constraint_accepts_state(hilbert, row) is False for row in rows),
        dtype=bool,
        count=len(rows),
    )
