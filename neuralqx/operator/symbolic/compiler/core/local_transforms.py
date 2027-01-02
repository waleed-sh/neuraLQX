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

"""Finite-domain facts about the final value at one active target coordinate."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np

from .actions import _Node, _UNKNOWN, _evaluate
from .kernel import KernelPlan, scalar_template

_MAX_LABELS = 64
_MAX_NODES = 128
_MAX_CASES = 256
_MAX_WORK = 65_536
_MAX_COORDINATES = 8192


@dataclass(frozen=True)
class LocalTransform:
    """Exact partial unary map on the source labels of an active coordinate.

    The pairs are sorted by input label. A missing label has no proven output
    and must never be used to drop a guard or infer that a weight is zero.
    The optional constants are alternative representations of the same map.
    Each operand fits the configuration dtype. Signed XOR uses the two's
    complement representation, so a mask of -1 flips every bit.
    """

    pairs: tuple[tuple[int, int], ...]
    constant: int | None
    displacement: int | None
    xor_mask: int | None

    @property
    def identity(self) -> bool:
        """Whether every active source label is unchanged."""
        return self.displacement == 0


def _classify(pairs: dict[int, int], dtype: np.dtype) -> LocalTransform | None:
    """Summarize a single-valued relation without extrapolating inactive rows."""
    if not pairs:
        return None
    limits = np.iinfo(dtype)
    entries = tuple(sorted(pairs.items()))

    def fixed(values: Iterator[int]) -> int | None:
        first = next(values)
        if limits.min <= first <= limits.max and all(v == first for v in values):
            return first
        return None

    return LocalTransform(
        pairs=entries,
        constant=fixed(y for x, y in entries),
        displacement=fixed(y - x for x, y in entries),
        xor_mask=fixed(x ^ y for x, y in entries),
    )


def _cost(roots: tuple[_Node, ...], size: int, dtype: np.dtype) -> int | None:
    """Check the exact-integer subset before recursive templating or evaluation.

    The proof evaluator tracks values before configuration casts. Exclude
    explicit conversions, mixed signedness, floating arithmetic and opaque
    operations. Count expanded uses so even a shared DAG has bounded cost.
    """
    source, target, active = roots
    stack = [(source, False), (target, False), (active, True)]
    count = 0
    while stack:
        count += 1
        node, predicate = stack.pop()
        op = node[0]
        if predicate != (
            op.startswith("predicate:") or (op == "const" and node[1] == "bool")
        ):
            return None
        if op == "read":
            if not 0 <= node[1] < size:
                return None
        elif op == "const":
            if node[1] == "bool":
                continue
            if np.dtype(node[-2]).kind != "i" or (
                dtype.kind == "u" and node[1] != "int"
            ):
                return None
        elif op in {
            "add",
            "sub",
            "mul",
            "neg",
            "abs_",
            "cast",
            "select",
            "predicate:eq",
            "predicate:ne",
            "predicate:lt",
            "predicate:gt",
            "predicate:le",
            "predicate:ge",
            "predicate:or",
            "predicate:and",
            "predicate:not",
        } or (op == "wrap" and len(node) == 4):
            if count + len(stack) + len(node) - 1 > _MAX_NODES:
                return None
            logical = op in {"predicate:or", "predicate:and", "predicate:not"}
            stack.extend(
                (child, logical or (op == "select" and i == 0))
                for i, child in enumerate(node[1:])
            )
        else:
            return None
    return count


def _prove(
    sites: tuple[int, ...],
    roots: tuple[_Node, ...],
    basis: tuple[int, ...],
    dtype: np.dtype,
) -> LocalTransform | None:
    """Project the active joint relation onto destination input and output.

    Evaluate the disjunction of member guards before observing the final
    ordered target. A witness with two outputs for one input disproves a
    unary map. No amount of agreement on a sampled subset establishes one.
    """
    source, target, active = roots
    bounds = [0, 0, 2**63]
    limits = np.iinfo(dtype)
    pairs: dict[int, int] = {}
    for labels in product(basis, repeat=len(sites)):
        values = dict(zip(sites, labels, strict=True))
        enabled = _evaluate(active, values, bounds)
        if enabled is _UNKNOWN:
            return None
        if enabled:
            x = values[source[1]]
            y = _evaluate(target, values, bounds)
            if y is _UNKNOWN or pairs.setdefault(x, y) != y:
                return None
        # The guard itself must also be exact on inactive configurations.
        # A narrowing intermediate can change which rows are active.
        if bounds[0] < max(limits.min, -bounds[2]) or bounds[1] > min(
            limits.max, bounds[2]
        ):
            return None
    return _classify(pairs, dtype)


class _DomainAnalysis:
    """One bounded memo for one uniform domain and one strong input dtype."""

    def __init__(self, basis: tuple[int, ...], size: int, dtype: np.dtype):
        self.basis = basis
        self.size = size
        self.dtype = dtype
        self.remaining = _MAX_WORK
        self.memo: dict[tuple[_Node, ...], LocalTransform | None] = {}

    def analyze(self, site: int, target: _Node, active: _Node) -> LocalTransform | None:
        """Reuse only when the target, guards and read aliases match jointly."""
        roots = (("read", site), target, active)
        cost = _cost(roots, self.size, self.dtype)
        if cost is None:
            return None
        key, sites = scalar_template(roots)
        if key in self.memo:
            return self.memo[key]
        cases = len(self.basis) ** len(sites)
        work = cost * cases
        if cases > _MAX_CASES or work > self.remaining:
            return None
        self.remaining -= work
        self.memo[key] = _prove(sites, roots, self.basis, self.dtype)
        return self.memo[key]


def analyze_plan(
    plan: KernelPlan, dtype: Any, *, hilbert_size: int, weak_type: bool
) -> dict[tuple[int, int], LocalTransform]:
    """Collect bounded facts without sampling, tracing JAX or changing the plan."""
    dtype = np.dtype(dtype)
    basis = plan.local_states
    if (
        weak_type
        or dtype.kind not in "iu"
        or plan.fallback_reason is not None
        or not 0 < len(basis) <= _MAX_LABELS
    ):
        return {}
    limits = np.iinfo(dtype)
    if any(type(x) is not int or not limits.min <= x <= limits.max for x in basis):
        return {}
    analysis = _DomainAnalysis(basis, hilbert_size, dtype)
    facts = {}
    remaining = _MAX_COORDINATES
    for position, branch in enumerate(plan.representatives):
        target = plan.actions[branch].target
        if target.opaque is not None or not target.coordinates:
            continue
        members = plan.connectivity.groups[position] if plan.connectivity else (branch,)
        if len(members) > _MAX_NODES:
            continue
        # A representative supplies a value, not the liveness of its class.
        # Zero amplitudes are intentionally not used to shrink the domain.
        predicates = tuple(
            ("predicate:and", *plan.actions[i].expressions[:2])
            for i in members
            if plan.actions[i].valid
        )
        if not predicates:
            continue
        active = ("predicate:or", *predicates)
        for site, expression in target.coordinates:
            if remaining == 0:
                return facts
            remaining -= 1
            fact = analysis.analyze(site, expression, active)
            if fact is not None:
                facts[position, site] = fact
    return facts
