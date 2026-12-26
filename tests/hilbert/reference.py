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


"""Host-side finite-basis references independent of neuraLQX and JAX."""

from collections import Counter
from itertools import product

import numpy as np


def singlets(spins):
    """Count spin-zero irreps by subtracting adjacent magnetic weight multiplicities."""
    weights = Counter({0: 1})
    for two_j in spins:
        combined = Counter()
        for weight, multiplicity in weights.items():
            for two_m in range(-two_j, two_j + 1, 2):
                combined[weight + two_m] += multiplicity
        weights = combined
    # Each nonzero integer-spin irrep has one m=0 and one m=1 state.
    return weights[0] - weights[2]


def assert_frequencies(counts, probabilities):
    """Compare independent categorical draws with simultaneous Bernstein bounds."""
    counts = np.asarray(counts)
    probabilities = np.asarray(probabilities)
    np.testing.assert_allclose(probabilities.sum(), 1)
    n = counts.sum()
    # The union bound gives a false rejection probability below 1e-6 for the table.
    log_tail = np.log(2 * len(counts) / 1e-6)
    bound = (
        np.sqrt(2 * n * probabilities * (1 - probabilities) * log_tail)
        + 2 * log_tail / 3
    )
    np.testing.assert_array_equal(counts[probabilities == 0], 0)
    assert np.all(np.abs(counts - n * probabilities) <= bound), (
        counts,
        n * probabilities,
    )


def product_states(*domains):
    return np.asarray(list(product(*domains)))


def dipole_basis(cutoff):
    """Couple the left and right pairs into the same irrep, separately at each end."""
    rows = []
    for edges in product(range(cutoff + 1), repeat=4):
        channels = [
            k
            for k in range(2 * cutoff + 1)
            if singlets((*edges[:2], k)) and singlets((*edges[2:], k))
        ]
        assert len(channels) == singlets(edges)
        rows.extend((*edges, a, b) for a, b in product(channels, repeat=2))
    return np.array(rows, dtype=np.int32)
