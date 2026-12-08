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


"""Tensor-product magnetic basis references for invariant and covariant volume."""

from functools import lru_cache
from itertools import permutations
from itertools import product

import numpy as np

from neuralqx.graph import Graph


def triangle_graph():
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    return Graph([(a, b), (b, c), (c, a)], is_planar=True)


def paths(spins, total=0):
    """Enumerate all triangle-rule couplings, retaining the requested final spin."""
    partial = [()]
    for spin in spins:
        partial = [
            (*path, result)
            for path in partial
            for previous in [path[-1] if path else 0]
            for result in range(abs(previous - spin), previous + spin + 1, 2)
        ]
    return [p for p in partial if (p[-1] if p else 0) == total]


@lru_cache(maxsize=256)
def coupled_basis(a, b, magnetic):
    """Diagonalize total J² in a product basis at fixed total magnetic projection."""
    m1 = np.array(
        [m for m in range(-a, a + 1, 2) if magnetic - m in range(-b, b + 1, 2)]
    )
    m2 = magnetic - m1
    diag = (a * (a + 2) + b * (b + 2) + 2 * m1 * m2) / 4
    ladder = np.sqrt((a - m1) * (a + m1 + 2) * (b + m2) * (b - m2 + 2)) / 4
    spectrum, vectors = np.linalg.eigh(
        np.diag(diag) + np.diag(ladder[:-1], 1) + np.diag(ladder[:-1], -1)
    )
    # In the Condon-Shortley convention the largest allowed first magnetic label has positive overlap.
    return m1, spectrum, vectors * np.sign(vectors[-1])


def cg(a, ma, b, mb, c, mc):
    if ma + mb != mc or ma not in range(-a, a + 1, 2) or mb not in range(-b, b + 1, 2):
        return 0.0
    if c not in range(abs(a - b), a + b + 1, 2) or mc not in range(-c, c + 1, 2):
        return 0.0
    m1, spectrum, vectors = coupled_basis(a, b, mc)
    return vectors[np.searchsorted(m1, ma), np.argmin(abs(spectrum - c * (c + 2) / 4))]


def magnetic_basis(spins, total=0, magnetic=0):
    """Independent explicit CG product, used only for small reference tests."""
    labels = tuple(product(*(range(-j, j + 1, 2) for j in spins)))
    basis = np.zeros((len(labels), len(paths(spins, total))))
    for col, path in enumerate(paths(spins, total)):
        for row, ms in enumerate(labels):
            if sum(ms) != magnetic:
                continue
            value = 1.0
            previous = 0
            mprevious = 0
            for spin, m, coupled in zip(spins, ms, path, strict=True):
                value *= cg(previous, mprevious, spin, m, coupled, mprevious + m)
                previous = coupled
                mprevious += m
            basis[row, col] = value
    return labels, basis


def generators(two_j):
    j = two_j / 2
    m = np.arange(-j, j + 1)
    plus = np.diag(np.sqrt(j * (j + 1) - m[:-1] * (m[:-1] + 1)), -1)
    return ((plus + plus.T) / 2, (plus - plus.T) / (2j), np.diag(m))


def magnetic_density(spins, triples):
    """Direct epsilon_abc J_i^a J_j^b J_k^c / 8, no recoupling formula."""
    dimension = int(np.prod(np.array(spins) + 1))
    result = np.zeros((dimension, dimension), dtype=complex)
    js = [generators(j) for j in spins]
    for i, j, k, sign in triples:
        for perm in permutations(range(3)):
            parity = (-1) ** sum(
                perm[a] > perm[b] for a in range(3) for b in range(a + 1, 3)
            )
            term = np.ones((1, 1))
            for leg, spin in enumerate(spins):
                matrix = (
                    js[leg][perm[(i, j, k).index(leg)]]
                    if leg in (i, j, k)
                    else np.eye(spin + 1)
                )
                term = np.kron(term, matrix)
            result += sign * parity * term / 8
    return result


def magnetic_sqrt(q):
    values, vectors = np.linalg.eigh(q)
    roots = np.sqrt(
        np.where(abs(values) > 1e-12 * np.max(abs(values), initial=0), abs(values), 0)
    )
    return (vectors * roots) @ vectors.conj().T


def reference_loop_volume(bra, ket, incoming, outgoing, segment, triples):
    """Unreduced magnetic calculation with both segment endpoints retained.

    Uses the Peter--Weyl product formula twice, a full magnetic-space volume,
    then the loop insertion. It does not use the spin-1/2 multiplicity blocks,
    adjacent-swap recoupling, or the endpoint cancellation of production code.
    """
    bra_labels, bra_basis = magnetic_basis(bra)
    ket_labels, ket_basis = magnetic_basis(ket)
    j = ket[segment]
    remote_m = j
    result = np.zeros((bra_basis.shape[1], ket_basis.shape[1]), dtype=complex)
    for shifted in (j - 1, j + 1):
        if shifted < 0:
            continue
        intermediate = list(ket)
        intermediate[segment] = shifted
        intermediate = tuple(intermediate)
        inter_labels = tuple(product(*(range(-x, x + 1, 2) for x in intermediate)))
        inter_lookup = {m: i for i, m in enumerate(inter_labels)}
        volume = magnetic_sqrt(magnetic_density(intermediate, triples))
        for a, b, c in product((-1, 1), repeat=3):
            remote = (
                cg(j, remote_m, 1, -c, shifted, remote_m - c)
                * cg(shifted, remote_m - c, 1, c, j, remote_m)
                * (-1) ** ((c - a) // 2)
            )
            if remote == 0:
                continue
            right = np.zeros((len(inter_labels), len(ket_labels)))
            for col, ms in enumerate(ket_labels):
                target = list(ms)
                target[segment] -= a
                target = tuple(target)
                if target in inter_lookup:
                    right[inter_lookup[target], col] = cg(
                        j, ms[segment], 1, -a, shifted, target[segment]
                    )
            # Apply h_segment followed by h_loop; other endpoint factors are
            # independent of magnetic labels at this vertex.
            left = np.zeros((len(bra_labels), len(inter_labels)))
            for row, ms in enumerate(bra_labels):
                source = list(ms)
                source[segment] -= b
                source[incoming] += b
                source[outgoing] -= a
                source = tuple(source)
                if source not in inter_lookup:
                    continue
                coefficient = cg(shifted, source[segment], 1, b, j, ms[segment])
                coefficient *= b * cg(
                    ket[incoming], source[incoming], 1, -b, bra[incoming], ms[incoming]
                )
                coefficient *= cg(
                    ket[outgoing], source[outgoing], 1, a, bra[outgoing], ms[outgoing]
                )
                left[row, inter_lookup[source]] = coefficient
            result += remote * (bra_basis.T @ left @ volume @ right @ ket_basis)
    return result
