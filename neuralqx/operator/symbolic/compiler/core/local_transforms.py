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

from dataclasses import dataclass

import numpy as np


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

    def fixed(values):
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
