# Copyright (c) 2026 The neuraLQX and nkDSL Authors - All rights reserved.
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


"""Type helpers and coercion helpers for iterator clauses."""

from __future__ import annotations

from collections.abc import Iterable
from collections.abc import Sequence
from functools import cache
from typing import Any
from typing import TypeAlias

from neuralqx.hilbert import DiscreteHilbertSpace
from neuralqx.operator.symbolic._sites import NativeSite
from neuralqx.operator.symbolic._sites import SiteAddress
from neuralqx.operator.symbolic._sites import StaticSite
from neuralqx.operator.symbolic._sites import graph_entity
from neuralqx.operator.symbolic.dsl.selectors import SiteSelector
from neuralqx.operator.symbolic.dsl.selectors import _fixed_address
from neuralqx.operator.symbolic.ir.term import KBodyIteratorSpec
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.typing import Edge
from neuralqx.utils.typing import Loop

IteratorSite: TypeAlias = StaticSite | SiteSelector
IteratorDomain: TypeAlias = (
    Iterable[IteratorSite | Iterable[IteratorSite]] | NativeSite | SiteSelector | Loop
)

IteratorLabels: TypeAlias = tuple[str, ...]
"""Canonical immutable tuple of iterator label names."""

IteratorIndexRows: TypeAlias = tuple[tuple[int, ...], ...]
"""Canonical immutable tuple of site-index rows."""

IteratorSpecTuple: TypeAlias = tuple[str | Sequence[str], IteratorDomain]
"""Two-tuple form accepted by iterator clauses: ``(labels, over)``."""


def normalize_index_rows(
    labels: IteratorLabels,
    index_sets: IteratorDomain,
    *,
    hilbert: DiscreteHilbertSpace | None = None,
) -> IteratorIndexRows:
    """Bind each row to flat sites. A one-label domain can contain bare sites."""
    arity = len(labels)
    # Built-in site and pair iterators already produce canonical rows.
    # Keep these tuples intact when they are passed through the builder again.
    if isinstance(index_sets, tuple) and all(
        type(row) is tuple and len(row) == arity and all(type(i) is int for i in row)
        for row in index_sets
    ):
        return index_sets
    if isinstance(index_sets, (NativeSite, SiteSelector)) or (
        isinstance(index_sets, Loop) and arity != 1
    ):
        index_sets = (index_sets,)

    @cache
    def resolve(address: SiteAddress) -> int:
        if hilbert is None:
            raise NeuralqxValueError(
                "Resolving a graph site requires the builder's Hilbert space."
            )
        return address.resolve(hilbert)

    def locate(site: IteratorSite) -> int:
        address = _fixed_address(site, allow_negative=True)
        return resolve(address) if isinstance(address, SiteAddress) else address

    rows = []
    for row in index_sets:
        if arity in (1, 2):
            row = graph_entity(row)
        if isinstance(row, Edge) and arity == 2:
            sites = row.vertices
        elif (
            isinstance(row, (NativeSite, SiteSelector, str))
            or not isinstance(row, Iterable)
            or getattr(row, "ndim", None) == 0
        ):
            # Edge and Vertex are themselves iterable, but each addresses one site.
            sites = (row,)
        else:
            sites = tuple(row)
        if len(sites) != arity:
            raise NeuralqxValueError(
                f"Iterator row must have length {arity} for labels of length {arity}, got {len(sites)}."
            )
        rows.append(tuple(locate(site) for site in sites))
    return tuple(rows)


def coerce_iterator_spec(
    spec: Any, *, hilbert: DiscreteHilbertSpace | None = None
) -> KBodyIteratorSpec:
    """Bind a static iterator descriptor or ``(labels, over)`` pair to its Hilbert space."""
    if isinstance(spec, tuple) and len(spec) == 2:
        labels, rows = spec
    elif hasattr(spec, "labels") and hasattr(spec, "index_sets"):
        labels, rows = spec.labels, spec.index_sets
    else:
        raise NeuralqxTypeError(
            "Iterator clause must return KBodyIteratorSpec, (labels, over), "
            "or an object exposing labels/index_sets."
        )
    if isinstance(labels, str):
        labels = (labels,)
    elif not isinstance(labels, tuple) or not all(isinstance(s, str) for s in labels):
        labels = tuple(str(label) for label in labels)
    indices = normalize_index_rows(labels, rows, hilbert=hilbert)
    if (
        isinstance(spec, KBodyIteratorSpec)
        and labels is spec.labels
        and indices is rows
    ):
        return spec
    return KBodyIteratorSpec(labels=labels, index_sets=indices)


__all__ = [
    "IteratorIndexRows",
    "IteratorLabels",
    "IteratorSpecTuple",
    "coerce_iterator_spec",
    "normalize_index_rows",
]
