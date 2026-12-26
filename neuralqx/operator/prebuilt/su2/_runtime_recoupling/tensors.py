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


"""Build fundamental insertions, pair scalars and the sparse volume density in a coupled basis."""

from functools import lru_cache
from itertools import product

import jax.numpy as jnp
import numpy as np

import jax

from .._recoupling import cg
from .._recoupling import paths
from .basis import path_basis
from .basis import path_index
from .contractions import _contract_program
from .contractions import reduced_product
from .wigner import triangle


@lru_cache(maxsize=128)
def _rank_paths(degree, insertions, target):
    spins = tuple(int(i in dict(insertions)) for i in range(degree))
    result = []
    for path in paths(spins, target):
        weight, previous_rank, previous_m = 1.0, 0, 0
        for i, rank in enumerate(path):
            magnetic = dict(insertions).get(i, 0)
            weight *= cg(
                previous_rank,
                previous_m,
                spins[i],
                magnetic,
                rank,
                previous_m + magnetic,
            )
            previous_rank, previous_m = rank, previous_m + magnetic
        if weight:
            result.append((path, weight))
    return tuple(result)


def fusion_overlap(
    bra, bp, ket, kp, insertions, logs, *, bra_total=0, ket_total=0, bra_m=0, ket_m=0
):
    """One, two or three fundamental maps, contracted in a coupled basis.

    bp/kp end in a path axis and support broadcasting. Insertions are static
    (leg, magnetic) pairs. The caller supplies the transpose factors.
    One total spin must be zero. This fixes the final tensor rank uniquely.
    """
    target = max(bra_total, ket_total)
    factor = cg(ket_total, ket_m, target, bra_m - ket_m, bra_total, bra_m)
    return factor * reduced_product(
        bra,
        bp,
        ket,
        kp,
        tuple(i for i, _ in insertions),
        _rank_paths(len(bra), insertions, target),
        logs,
    )


def dot_element(spins, bp, kp, first, second, logs):
    """Evaluate the scalar product of two leg generators in the reduced basis."""
    amplitude = (
        -np.sqrt(3.0)
        * jnp.sqrt(
            spins[first] * (spins[first] + 2.0) * spins[second] * (spins[second] + 2.0)
        )
        / 4
    )
    positions = jnp.arange(len(spins))
    ranks = 2 * ((positions >= first) & (positions < second)).astype(jnp.int32)
    local = 2 * ((positions == first) | (positions == second)).astype(jnp.int32)
    return amplitude * _contract_program(spins, bp, spins, kp, local, ranks, logs)


def density_action(spins, cutoff, triples, logs, total=1):
    """Sparse commutator action on a fixed total-spin multiplicity space.

    Pair scalars only change channels between their two legs by 0,+/-1.
    Their gather stencils therefore have width independent of the cutoff.
    The resulting stencil stores the sparse action of Q and a row-sum bound.
    """
    basis, valid = path_basis(spins, cutoff, total)
    variable = tuple(range(1, len(spins) - 1))
    shifts = np.zeros((3 ** len(variable), len(spins)), dtype=np.int32)
    if variable:
        shifts[:, variable] = np.asarray(
            tuple(product((-2, 0, 2), repeat=len(variable)))
        )
    changes = jnp.asarray(shifts)[None, :, :]
    bra = basis[:, None, :]
    ket = bra + changes
    indices, good = path_index(spins, ket, cutoff, total)
    good &= valid[:, None] & valid[indices]
    values = jnp.zeros(indices.shape, dtype=jnp.complex128)
    terms = jnp.asarray(triples, dtype=jnp.int32).reshape((-1, 4))
    positions = jnp.arange(len(spins))

    def evaluate_term(term, values):
        i, j, k, sign = terms[term]
        left = (positions >= i) & (positions < j)
        right = (positions >= j) & (positions < k)
        ma = bra + changes * left
        mb = bra + changes * right

        def admissible(p):
            value, previous = True, 0
            for leg in range(len(spins)):
                value &= triangle(previous, spins[leg], p[..., leg])
                previous = p[..., leg]
            return value

        forward = dot_element(spins, bra, ma, i, j, logs) * dot_element(
            spins, ma, ket, j, k, logs
        )
        reverse = dot_element(spins, ket, mb, i, j, logs) * dot_element(
            spins, mb, bra, j, k, logs
        )
        active = jnp.all((changes == 0) | (left | right), axis=-1)
        # Write the skew-symmetric stencil explicitly. Forming a commutator
        # afresh during every CG matvec would introduce inconsistent roundoff
        # in singular Q blocks and corrupt the small-shift solves.
        return values + (1j * sign / 8) * jnp.where(
            active,
            jnp.where(admissible(ma), forward, 0.0)
            - jnp.where(admissible(mb), reverse, 0.0),
            0.0,
        )

    def add_term(term, values):
        return jax.lax.cond(
            terms[term, 3] != 0, lambda v: evaluate_term(term, v), lambda v: v, values
        )

    if len(terms):
        values = jax.lax.fori_loop(0, len(terms), add_term, values)
    values = jnp.where(good, values, 0.0)

    def apply(vector):
        return jnp.sum(values * vector[indices], axis=-1)

    bound = jnp.max(jnp.sum(abs(values), axis=-1))
    return basis, valid, apply, bound


@lru_cache(maxsize=128)
def loop_ranks(degree, incoming, outgoing):
    weights = {}
    for m in (-1, 1):
        for ranks, weight in _rank_paths(degree, ((incoming, -m), (outgoing, m)), 0):
            weights[ranks] = weights.get(ranks, 0.0) + m * weight
    return tuple((p, w) for p, w in weights.items() if abs(w) > 1e-14)


@lru_cache(maxsize=128)
def insertion_ranks(degree, incoming, outgoing, segment):
    """Contract both loop orientations and the two free spinor indices."""
    weights = {}
    for inc, out in ((incoming, outgoing), (outgoing, incoming)):
        for a, b in product((-1, 1), repeat=2):
            for ranks, weight in _rank_paths(
                degree, ((inc, -b), (out, a), (segment, b)), 1
            ):
                weight *= a * b * cg(1, -a, 1, a, 0, 0)
                weights[ranks] = weights.get(ranks, 0.0) + weight
    return tuple((p, w) for p, w in weights.items() if abs(w) > 1e-14)
