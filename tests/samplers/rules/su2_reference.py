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


"""Enumerate spin addition paths and proposal decisions on a two-vertex dipole."""

from functools import lru_cache
from itertools import combinations
from itertools import product
from math import prod

import numpy as np


@lru_cache(None)
def channel_law(edges):
    paths = [(edges[0],)]
    for spin in edges[1:]:
        paths = [
            (*path, j)
            for path in paths
            for j in range(abs(path[-1] - spin), path[-1] + spin + 1, 2)
        ]
    channels = sorted({path[1:-2] for path in paths if path[-1] == 0})
    # Count distinct next choices that can finish at spin zero, by brute-force
    # enumeration. Their product need not be uniform over complete channels.
    return {
        path: 1
        / prod(
            len({other[i] for other in channels if other[:i] == path[:i]})
            for i in range(len(path))
        )
        for path in channels
    }


def dipole_states(n, cutoff, sector):
    return np.array(
        [
            (*edges, *left, *right)
            for edges in product(range(cutoff + 1), repeat=n)
            if sector is None or tuple(x % 2 for x in edges) == sector
            for left, right in product(channel_law(edges), repeat=2)
        ],
        dtype=np.int32,
    )


def edge_events(family, x, cutoff, sector, pairs, coherence):
    n = len(x)
    all_pairs = list(combinations(range(n), 2))
    if family == "vertex":
        for v in range(2):
            yield x, (v,), 0.5
    elif family == "edge":
        for i in range(n):
            choices = range(x[i] % 2, cutoff + 1, 2)
            for value in choices:
                yield (*x[:i], value, *x[i + 1 :]), (0, 1), 1 / (n * len(choices))
    elif family == "exchange":
        selection = all_pairs if pairs is None else pairs
        for i, j in selection:
            y = list(x)
            y[i], y[j] = y[j], y[i]
            yield tuple(y), (0, 1), 1 / len(selection)
    elif family == "loop":
        for i, j in all_pairs:
            for a, b in product((-1, 1), repeat=2):
                sign_probability = (1 - coherence) / 4 + coherence * int(a == b) / 2
                y = list(x)
                delta = 1 if sector is None else 2
                y[i] += a * delta
                y[j] += b * delta
                yield tuple(y), (0, 1), sign_probability / len(all_pairs)
    else:
        parities = (
            [sector]
            if sector is not None
            else [p for p in product((0, 1), repeat=n) if sum(p) % 2 == 0]
        )
        for parity in parities:
            choices = [range(p, cutoff + 1, 2) for p in parity]
            for edges in product(*choices):
                yield edges, (0, 1), 1 / (len(parities) * prod(map(len, choices)))


def component_matrix(basis, n, cutoff, sector, family, pairs=None, coherence=0.0):
    q = np.zeros((len(basis), len(basis)))
    rows = {tuple(x): i for i, x in enumerate(basis)}
    channels = max(n - 3, 0)
    for i, source in enumerate(basis):
        spins = tuple(source[:n])
        old = (tuple(source[n : n + channels]), tuple(source[n + channels :]))
        for edges, touched, p in edge_events(
            family, spins, cutoff, sector, pairs, coherence
        ):
            if (
                min(edges) < 0
                or max(edges) > cutoff
                or (sector is not None and tuple(x % 2 for x in edges) != sector)
            ):
                q[i, i] += p
                continue
            law = channel_law(edges)
            if not law:
                q[i, i] += p
                continue
            choices = [
                law.items() if v in touched else [(old[v], 1.0)] for v in range(2)
            ]
            for (a, pa), (b, pb) in product(*choices):
                q[i, rows[(*edges, *a, *b)]] += p * pa * pb
    np.testing.assert_allclose(q.sum(axis=1), 1, atol=2e-14)
    return q
