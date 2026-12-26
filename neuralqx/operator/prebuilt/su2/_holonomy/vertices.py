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


"""Local fundamental-holonomy intertwiners, including covariant insertions."""

from __future__ import annotations

from functools import lru_cache
from itertools import product

import numpy as np

from .._recoupling import density
from .._recoupling import fusion
from .._recoupling import overlap
from .._recoupling import paths
from .._tables import sector_layout
from .._tables import sector_number
from .._volume_compile import DEFAULT_VOLUME_EVALUATION


def loop_vertex(bra, ket, incoming, outgoing):
    """Two fundamental insertions contracted with epsilon at a loop vertex."""
    bs, ks = paths(bra), paths(ket)
    result = np.zeros((len(bs), len(ks)))
    for magnetic in (-1, 1):
        maps = {
            incoming: fusion(ket[incoming], bra[incoming], -magnetic),
            outgoing: fusion(ket[outgoing], bra[outgoing], magnetic),
        }
        for b, bp in enumerate(bs):
            for k, kp in enumerate(ks):
                result[b, k] += magnetic * overlap(bra, bp, ket, kp, maps)
    return result


@lru_cache(maxsize=2048)
def right_insertion(
    spins, segment, shifted, magnetic, triples, volume=DEFAULT_VOLUME_EVALUATION
):
    """V h_e^-1 on invariant input, in a total-spin-1/2 multiplicity basis.

    The spin shifted above the external cutoff is intentionally retained.
    The free spinor is a gauge index, not an extra geometric edge.
    """
    modified = list(spins)
    modified[segment] = shifted
    modified = tuple(modified)
    source, target = paths(spins), paths(modified, 1)
    matrix = np.zeros((len(target), len(source)))
    maps = {segment: fusion(spins[segment], shifted, -magnetic)}
    for r, rp in enumerate(target):
        for c, cp in enumerate(source):
            matrix[r, c] = magnetic * overlap(
                modified, rp, spins, cp, maps, bra_m=-magnetic
            )
    return modified, volume.apply(density(modified, triples, total=1), matrix)


def loop_volume_vertex(
    bra, ket, incoming, outgoing, segment, triples, volume=DEFAULT_VOLUME_EVALUATION
):
    r"""Local tensor of Tr(h_loop h_segment V h_segment^-1).

    Source/target endpoint contractions of the two segment holonomies cancel
    at its remote end. Its spin is consequently unchanged. At this vertex the
    two covariant fusion maps surround the *total-spin-1/2* volume block.
    Contracting the free spinor only after applying V is essential.
    """
    bs, ks = paths(bra), paths(ket)
    result = np.zeros((len(bs), len(ks)))
    j = ket[segment]
    for shifted in (j - 1, j + 1):
        if shifted < 0:
            continue
        for a in (-1, 1):
            modified, right = right_insertion(ket, segment, shifted, a, triples, volume)
            intermediate = paths(modified, 1)
            for b in (-1, 1):
                maps = {
                    incoming: fusion(ket[incoming], bra[incoming], -b),
                    outgoing: fusion(ket[outgoing], bra[outgoing], a),
                    segment: fusion(bra[segment], shifted, -b).T,
                }
                left = np.empty((len(bs), len(intermediate)))
                for row, bp in enumerate(bs):
                    for col, kp in enumerate(intermediate):
                        left[row, col] = overlap(bra, bp, modified, kp, maps, ket_m=-a)
                result += left @ right
    return result


def _epsilon(triples, i, j, k):
    indices = (i, j, k)
    sorted_indices = tuple(sorted(indices))
    sign = next((t[3] for t in triples if t[:3] == sorted_indices), 0)
    inversions = sum(indices[a] > indices[b] for a in range(3) for b in range(a + 1, 3))
    return (-1 if inversions % 2 else 1) * sign


@lru_cache(maxsize=128)
def vertex_table(
    cutoff,
    degree,
    incoming,
    outgoing,
    budget,
    triples=None,
    volume=DEFAULT_VOLUME_EVALUATION,
):
    """Rows indexed by bra sector, pair shift, bra channel, ket channel.

    When triples are supplied this is the sum of Hamiltonian segment terms
    for one based loop. Edge Peter--Weyl normalization is split equally over
    its endpoints, so conjugate transposition is local even at the cutoff.
    """
    sectors, bases, _channels, valid = sector_layout(cutoff, degree, budget)
    count, capacity = valid.shape
    budget.check(
        "holonomy tensor entries",
        count * 4 * capacity * capacity,
        budget.max_table_entries,
    )
    if triples is not None:
        for spins in sectors:
            if not paths(spins):
                continue
            for segment in range(degree):
                if segment in (incoming, outgoing):
                    continue
                modified = list(spins)
                modified[segment] += 1
                budget.check(
                    "covariant intertwiner multiplicity",
                    len(paths(tuple(modified), 1)),
                    budget.max_sector_dimension,
                )
    table = np.zeros((count, 4, capacity, capacity))
    for sector, bra in enumerate(sectors):
        if not bases[sector]:
            continue
        for branch, (di, do) in enumerate(product((-1, 1), repeat=2)):
            ket = list(bra)
            ket[incoming] += di
            ket[outgoing] += do
            ket = tuple(ket)
            if min(ket) < 0 or max(ket) > cutoff:
                continue
            nbra, nket = len(bases[sector]), len(paths(ket))
            if nket == 0:
                continue
            if triples is None:
                block = loop_vertex(bra, ket, incoming, outgoing)
            else:
                block = np.zeros((nbra, nket))
                for segment in range(degree):
                    if segment in (incoming, outgoing):
                        continue
                    sign = _epsilon(triples, outgoing, incoming, segment)
                    if sign == 0:
                        continue
                    # Tr(h_loop-h_loop^-1) V is identically zero for SU(2).
                    # Reversing the loop changes every ordinary vertex tensor
                    # and edge epsilon; after combining, the special vertex
                    # contributes minus the SUM of its two orientations.
                    block -= sign * (
                        loop_volume_vertex(
                            bra, ket, incoming, outgoing, segment, triples, volume
                        )
                        + loop_volume_vertex(
                            bra, ket, outgoing, incoming, segment, triples, volume
                        )
                    )
            normalization = (
                ((ket[incoming] + 1) * (ket[outgoing] + 1))
                / ((bra[incoming] + 1) * (bra[outgoing] + 1))
            ) ** 0.25
            table[sector, branch, :nbra, :nket] = normalization * block
    table.flags.writeable = False
    return table


def adjoint_table(table, cutoff, degree, incoming, outgoing, budget):
    """Store each transposed channel block under its reverse spin transition."""
    sectors, _bases, _, _ = sector_layout(cutoff, degree, budget)
    result = np.zeros_like(table)
    for sector, bra in enumerate(sectors):
        for branch, (di, do) in enumerate(product((-1, 1), repeat=2)):
            ket = list(bra)
            ket[incoming] += di
            ket[outgoing] += do
            if min(ket) < 0 or max(ket) > cutoff:
                continue
            other = sector_number(ket, cutoff)
            # Negating both shifts reverses their two-bit branch index.
            # The old ket sector now labels the bra of the adjoint row.
            result[other, 3 - branch] = table[sector, branch].T.conj()
    return result
