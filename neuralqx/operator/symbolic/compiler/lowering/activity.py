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

"""Conservative, host-only activity proofs for ordered target classes."""

from __future__ import annotations

from enum import Enum
from enum import auto
from itertools import product
from typing import Any

import numpy as np

from ..core.actions import _Node
from ..core.kernel import KernelPlan


class Activity(Enum):
    """What can be established about a reduced matrix element on its domain."""

    ZERO = auto()
    NONZERO = auto()
    MAYBE = auto()


# Possible signs before reducing an equivalence class. A varying nonzero
# signed term suffices for a singleton but may cancel in a sum.
_ZERO, _POSITIVE, _NEGATIVE, _COMPLEX = 1, 2, 4, 8
_UNKNOWN = _ZERO | _POSITIVE | _NEGATIVE | _COMPLEX

# Work with bounds valid in both precision modes. At most 20 significant
# integer bits leave room for every intermediate product in host int64.
_MAX_EXACT = 2**20
_MIN_NORMAL = float(np.finfo(np.float32).tiny)
_MAX_NORMAL = float(np.finfo(np.float32).max)
_MAX_CASES = 256
_MAX_WORK = 65_536


def _integer_values(
    node: _Node, rows: np.ndarray, limit: int, budget: list[int], depth: int = 0
) -> np.ndarray | int | None:
    """Evaluate small integral DAGs only when all intermediates fit exactly.

    Use a wider host accumulator, capped at 20 input bits for products.
    Exclude typed promotions, casts, division, roots and mixed arithmetic.
    An unsupported expression merely leaves its own group undecided.
    """
    budget[0] -= len(rows)
    if budget[0] < 0 or depth > 64:
        return None
    kind = node[0]
    if kind == "input":
        return rows[:, node[1]]
    if kind == "const" and node[1] == "int" and abs(node[-1]) <= limit:
        return node[-1]
    if kind not in {"neg", "abs_", "add", "sub", "mul", "pow"}:
        return None
    a = _integer_values(node[1], rows, limit, budget, depth + 1)
    if a is None:
        return None
    if kind == "neg":
        result = -a
    elif kind == "abs_":
        result = np.abs(a)
    elif kind == "pow":
        if node[2][0:2] != ("const", "int") or node[2][-1] != 2:
            return None
        result = a * a
    else:
        b = _integer_values(node[2], rows, limit, budget, depth + 1)
        if b is None:
            return None
        result = a + b if kind == "add" else a - b if kind == "sub" else a * b
    return result if np.all(np.abs(result) <= limit) else None


def _signs(node: _Node, rows: np.ndarray | None, limit: int, budget: list[int]) -> int:
    """Bound possible signs without tracing a second device computation."""
    if node[0] == "const":
        value = node[-1]
        if type(value) not in (int, float, complex, bool):
            return _UNKNOWN
        if value == 0:
            return _ZERO
        # A typed integer can narrow to zero in 32-bit mode. A typed
        # floating constant can flush in its original precision before
        # being promoted to the matrix-element dtype.
        if isinstance(value, int):
            if abs(value) > np.iinfo(np.int32).max:
                return _UNKNOWN
        else:
            original = np.dtype(node[-2])
            if original.kind not in "fc" or not np.isfinite(value):
                return _UNKNOWN
            magnitude = max(abs(value.real), abs(value.imag))
            tiny = max(_MIN_NORMAL, float(np.finfo(original).tiny))
            if not tiny <= magnitude <= _MAX_NORMAL:
                return _UNKNOWN
            if isinstance(value, complex):
                return _COMPLEX
        return _POSITIVE if value > 0 else _NEGATIVE
    if rows is None:
        return _UNKNOWN
    sign = 1
    # A final normal real scale preserves zero and can only reverse sign.
    if node[0] == "mul":
        for i in (1, 2):
            scale = node[i]
            if (
                scale[:2] == ("const", "float")
                and _MIN_NORMAL <= abs(scale[-1]) <= _MAX_NORMAL / _MAX_EXACT
            ):
                sign = 1 if scale[-1] > 0 else -1
                node = node[3 - i]
                break
    values = _integer_values(node, rows, limit, budget)
    if values is None:
        return _UNKNOWN
    values = np.asarray(values) * sign
    return (
        (_POSITIVE if np.any(values > 0) else 0)
        | (_NEGATIVE if np.any(values < 0) else 0)
        | (_ZERO if np.any(values == 0) else 0)
    )


def _reduce(signs: list[int]) -> Activity:
    """Avoid relying on reassociation or cancellation of floating-point sums."""
    terms = [s for s in signs if s != _ZERO]
    if not terms:
        return Activity.ZERO
    if len(terms) == 1 and not (terms[0] & _ZERO):
        return Activity.NONZERO
    for direction in (_POSITIVE, _NEGATIVE):
        if direction in terms and all(
            s in (direction, direction | _ZERO) for s in terms
        ):
            return Activity.NONZERO
    return Activity.MAYBE


def group_activity(
    plan: KernelPlan, source_dtype: Any, dtype: Any
) -> tuple[Activity, ...]:
    """Classify each collision-free group at the effective trace dtypes.

    Empty information requests general assembly. Analysis uses the finite
    local domain only, never sampled states. The budget counts rows times
    expression nodes across shared templates. Unsupported groups cannot
    invalidate independent proofs for neighbouring groups.
    """
    conn = plan.connectivity
    source = np.dtype(source_dtype)
    output = np.dtype(dtype)
    if (
        conn is None
        or conn.collision_components
        or source.kind not in "iuf"
        or output.kind not in "fc"
        or output.itemsize < 4
        or plan.fallback_reason is not None
    ):
        return ()
    basis = plan.local_states
    # Unsigned subtraction, narrow floats and typed mixed arithmetic
    # require different overflow rules. Only literal proofs apply to them.
    limit = 0
    if source.kind == "i":
        limit = min(_MAX_EXACT, np.iinfo(source).max)
    elif source.kind == "f" and source.itemsize >= 4:
        limit = min(_MAX_EXACT, 2 ** (np.finfo(source).nmant + 1))
    integral = (
        limit > 0
        and 0 < len(basis) <= _MAX_CASES
        and all(type(v) is int and abs(v) <= limit for v in basis)
    )
    budget = [_MAX_WORK]
    signs = [_UNKNOWN] * len(plan.actions)
    for batch in plan.scalar_batches:
        term, emission, amplitude = batch.expressions
        guards = (term, emission)
        if not plan.actions[batch.actions[0]].valid or any(
            g[0] == "const" and g[-1] is False for g in guards
        ):
            possibilities = _ZERO
        else:
            rows = None
            slots = len(batch.indices[0])
            if integral and slots <= 8 and amplitude[0] != "const":
                cases = len(basis) ** slots
                if cases <= min(_MAX_CASES, budget[0]):
                    rows = np.array(
                        list(product(basis, repeat=slots)), np.int64
                    ).reshape(cases, slots)
            possibilities = _signs(amplitude, rows, limit, budget)
            if possibilities == _COMPLEX and output.kind != "c":
                # Discarding an imaginary component can yield exactly zero.
                possibilities = _UNKNOWN
            if not all(g[0] == "const" and g[-1] is True for g in guards):
                possibilities |= _ZERO
        for action in batch.actions:
            signs[action] = possibilities
    return tuple(_reduce([signs[i] for i in group]) for group in conn.groups)
