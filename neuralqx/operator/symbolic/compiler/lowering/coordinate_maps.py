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

"""Static elementwise materialisation of proven integer coordinate maps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np

from ..core.kernel import KernelPlan
from .coalescing import _proofs_apply


def _rows(table: np.ndarray, indices: Any | None) -> Any:
    """Select class descriptors, or broadcast the original table unchanged."""
    data = jnp.asarray(table)
    if indices is None:
        return data
    # Clip the padding sentinel to a legal row. Mask the resulting target
    # in apply(), since a zero descriptor can copy a nonzero source.
    return jnp.take(data, indices, axis=0, mode="clip")


@dataclass(frozen=True, eq=False)
class CoordinateMap:
    """One bounded operation on a broadcast view of the source configurations.

    The host table has one row per target class and one column per site.
    For a shared unary map it is a Boolean write mask. For replacement it
    contains the new values and a separate mask distinguishes writes of zero.
    No table depends on a sample, a device count or an operator name.
    """

    kind: str
    table: np.ndarray
    writes: np.ndarray | None = None
    changes: tuple[tuple[int, int], ...] = ()

    def _replacements(self, indices: Any | None) -> tuple[Any, Any]:
        """Return the write mask and literal values with one lookup when possible."""
        assert self.writes is not None
        if indices is not None:
            literals = self.table[self.writes]
            if literals.size and np.all(literals == literals[0]):
                return _rows(self.writes, indices), jnp.asarray(literals[0])

            # Encode "leave unchanged" only with a value absent from all
            # writes. A source may legitimately contain that same value.
            limits = np.iinfo(self.table.dtype)
            for bound in (limits.min, limits.max):
                unused = self.table.dtype.type(bound)
                if not np.any(literals == unused):
                    values = _rows(np.where(self.writes, self.table, unused), indices)
                    return values != unused, values
        # Both endpoints may be real writes. Keep the two tables exact.
        return _rows(self.writes, indices), _rows(self.table, indices)

    def apply(self, flat: Any, *, indices: Any | None = None) -> Any:
        """Construct all targets or only the classes selected for each sample.

        Args:
            flat: Integer configurations with shape (batch, sites).
            indices: Optional (batch, slots) class indices in stable output order.
                The class count is the padding sentinel from connection_indices.

        Returns:
            Configurations of shape (batch, slots, sites), with zeros in
            padding slots. Without indices, produce one row per class in
            the original order, including inactive estimator slots.
        """

        source = flat[:, None, :]
        if self.kind == "xor":
            targets = jnp.bitwise_xor(source, _rows(self.table, indices))
        elif self.kind == "add":
            targets = source + _rows(self.table, indices)
        elif self.kind == "replace":
            mask, values = self._replacements(indices)
            targets = jnp.where(mask, values, source)
        else:
            # Use the original input in every comparison for simultaneous
            # permutations, including cycles of three or more labels.
            updated = flat
            for label, value in self.changes:
                updated = jnp.where(
                    flat == label, jnp.asarray(value, flat.dtype), updated
                )
            targets = jnp.where(_rows(self.table, indices), updated[:, None, :], source)
        if indices is None:
            return targets
        return jnp.where(indices[..., None] < self.table.shape[0], targets, 0)


def coordinate_map(plan: KernelPlan, size: int, dtype: Any) -> CoordinateMap | None:
    """Choose one exact map for the entire target table, or keep the old schedule.

    Proofs hold on active rows only. A zero-weight target can still determine
    the first occurrence of a runtime collision, so retain every original
    coordinate when collision assembly is required. Opaque targets can also
    feed amplitude expressions through unresolved emitted-state reads.

    The caller must pass the canonical, strongly typed configuration dtype.
    The existing dense cell budget caps static storage. No batch-sized
    mask is built on the host. A partial set of facts is never a schedule.
    """
    dtype = np.dtype(dtype)
    shape = (len(plan.representatives), size)
    if dtype.kind not in "iu" or not 0 < shape[0] * size <= plan.dense_table_limit:
        return None
    conn = plan.connectivity
    if conn is not None and (
        conn.collision_components or not _proofs_apply(dtype, conn)
    ):
        return None
    targets = [plan.actions[i].target for i in plan.representatives]
    if any(t.opaque is not None for t in targets):
        return None
    required = sum(len(t.coordinates) for t in targets)
    if not required:
        return None
    facts = plan.coordinate_transformations(dtype, hilbert_size=size)
    if len(facts) != required:
        return None

    writes = {idx: f for idx, f in facts.items() if not f.identity}
    for kind, field in (
        ("xor", "xor_mask"),
        ("add", "displacement"),
        ("replace", "constant"),
    ):
        if all(getattr(f, field) is not None for f in writes.values()):
            table = np.zeros(shape, dtype=dtype)
            mask = np.zeros(shape, dtype=bool) if kind == "replace" else None
            for index, fact in writes.items():
                table[index] = getattr(fact, field)
                if mask is not None:
                    mask[index] = True
            return CoordinateMap(kind, table, mask)

    # A small common lookup can be evaluated once per source. Avoid a
    # class-by-site-by-label table and unbounded chains of selects.
    changes = {}
    for fact in writes.values():
        for label, value in fact.pairs:
            if changes.setdefault(label, value) != value or len(changes) > 4:
                return None
    mask = np.zeros(shape, dtype=bool)
    for index in writes:
        mask[index] = True
    return CoordinateMap(
        "unary", mask, changes=tuple((x, y) for x, y in changes.items() if x != y)
    )
