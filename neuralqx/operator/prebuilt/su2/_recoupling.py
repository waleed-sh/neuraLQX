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


"""Condon--Shortley recoupling, using integer (twice-spin) labels.

The host compiler enumerates vertex multiplicity spaces and uses exact
rational Racah sums to retain their signs. JAX kernels apply the resulting
coefficients to spin network configurations.
"""

from __future__ import annotations

from fractions import Fraction
from functools import lru_cache
from math import factorial
from math import sqrt

import numpy as np
from scipy import sparse

from neuralqx.utils.errors import NeuralqxArithmeticError


def triangle(a, b, c):
    return min(a, b, c) >= 0 and abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def phase(n):
    return -1 if n % 2 else 1


def _signed_sqrt(value, square):
    # Multiply before converting to float: avoids cancellation and overflow in
    # factorial Racah sums even when individual terms are enormous.
    return (1 if value >= 0 else -1) * sqrt(float(value * value * square))


@lru_cache(maxsize=131072)
def cg(a, ma, b, mb, c, mc):
    """Real Clebsch--Gordan coefficient <a ma,b mb|c mc>."""
    if not triangle(a, b, c) or ma + mb != mc:
        return 0.0
    if any(abs(m) > j or (j - m) % 2 for j, m in ((a, ma), (b, mb), (c, mc))):
        return 0.0
    x, y, z = (a + b - c) // 2, (a - b + c) // 2, (-a + b + c) // 2
    square = Fraction(
        (c + 1) * factorial(x) * factorial(y) * factorial(z),
        factorial((a + b + c) // 2 + 1),
    )
    for j, m in ((a, ma), (b, mb), (c, mc)):
        square *= factorial((j + m) // 2) * factorial((j - m) // 2)
    u, v = (a - ma) // 2, (b + mb) // 2
    w, t = (c - b + ma) // 2, (c - a - mb) // 2
    total = Fraction(0)
    for k in range(max(0, -w, -t), min(x, u, v) + 1):
        denominator = (
            factorial(k)
            * factorial(x - k)
            * factorial(u - k)
            * factorial(v - k)
            * factorial(w + k)
            * factorial(t + k)
        )
        total += Fraction(phase(k), denominator)
    return _signed_sqrt(total, square)


def _delta_square(a, b, c):
    return Fraction(
        factorial((a + b - c) // 2)
        * factorial((a - b + c) // 2)
        * factorial((-a + b + c) // 2),
        factorial((a + b + c) // 2 + 1),
    )


@lru_cache(maxsize=131072)
def six_j(a, b, c, d, e, f):
    """Wigner 6j symbol for rows (a, b, c) and (d, e, f), summed as exact rationals."""
    triangles = ((a, b, c), (a, e, f), (d, b, f), (d, e, c))
    if not all(triangle(*row) for row in triangles):
        return 0.0
    square = Fraction(1)
    for row in triangles:
        square *= _delta_square(*row)
    lower = ((a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2)
    upper = ((a + b + d + e) // 2, (a + c + d + f) // 2, (b + c + e + f) // 2)
    total = Fraction(0)
    for z in range(max(lower), min(upper) + 1):
        denominator = 1
        for value in lower:
            denominator *= factorial(z - value)
        for value in upper:
            denominator *= factorial(value - z)
        total += Fraction(phase(z) * factorial(z + 1), denominator)
    return _signed_sqrt(total, square)


@lru_cache(maxsize=8192)
def paths(spins: tuple[int, ...], total: int = 0):
    """All left-comb cumulative spins a_1,...,a_n with final spin total."""
    if not spins:
        return ((),) if total == 0 else ()
    partial = [(spins[0],)]
    for i, spin in enumerate(spins[1:], 1):
        suffix = spins[i + 1 :]
        remaining = sum(suffix)
        minimum = max(2 * max(suffix, default=0) - remaining, remaining % 2)
        lower = max(0, minimum - total, total - remaining)
        upper = remaining + total
        partial = [
            (*p, q)
            for p in partial
            for q in _couplings_between(p[-1], spin, lower, upper)
            if (q + total + remaining) % 2 == 0
        ]
    return tuple(p for p in partial if p[-1] == total)


def _couplings_between(a, b, lower, upper):
    lo = max(abs(a - b), lower)
    lo += (a + b - lo) % 2
    return range(lo, min(a + b, upper) + 1, 2)


def stored_channels(path):
    return path[1:-2] if len(path) >= 4 else ()


@lru_cache(maxsize=32768)
def chain_tensor(previous, spin, coupled):
    result = np.zeros((previous + 1, spin + 1, coupled + 1))
    for i, m in enumerate(range(-previous, previous + 1, 2)):
        for j, n in enumerate(range(-spin, spin + 1, 2)):
            q = m + n
            if abs(q) <= coupled and (q + coupled) % 2 == 0:
                result[i, j, (q + coupled) // 2] = cg(previous, m, spin, n, coupled, q)
    result.flags.writeable = False
    return result


@lru_cache(maxsize=2048)
def _overlap_contraction_path(shapes):
    # The greedy plan depends only on these small operand shapes. Reuse the
    # same contraction order as optimize=True, without repeating its search
    # for every pair of paths and magnetic insertions. Broadcast views avoid
    # allocating large dummy operands when planning higher-spin contractions.
    operands = tuple(np.broadcast_to(0.0, shape) for shape in shapes)
    return np.einsum_path("ab,amc,bnd,mn->cd", *operands, optimize=True)[0]


def overlap(
    bra_spins, bra_path, ket_spins, ket_path, operators=None, *, bra_m=0, ket_m=0
):
    """Contract two coupled chains with local leg maps, without a magnetic lift."""
    env = np.ones((1, 1))
    previous_b = previous_k = 0
    operators = {} if operators is None else operators
    for i, (jb, jk, ab, ak) in enumerate(
        zip(bra_spins, ket_spins, bra_path, ket_path, strict=True)
    ):
        op = operators.get(i)
        if op is None:
            if jb != jk:
                return 0.0
            op = np.eye(jb + 1)
        left = chain_tensor(previous_b, jb, ab)
        right = chain_tensor(previous_k, jk, ak)
        path = _overlap_contraction_path((env.shape, left.shape, right.shape, op.shape))
        env = np.einsum("ab,amc,bnd,mn->cd", env, left, right, op, optimize=path)
        previous_b, previous_k = ab, ak
    return float(env[(previous_b + bra_m) // 2, (previous_k + ket_m) // 2])


@lru_cache(maxsize=32768)
def fusion(j, target, magnetic):
    """Map V_j -> V_target by a fundamental component magnetic=+/-1."""
    out = np.zeros((target + 1, j + 1))
    for col, m in enumerate(range(-j, j + 1, 2)):
        n = m + magnetic
        if abs(n) <= target and (n + target) % 2 == 0:
            out[(n + target) // 2, col] = cg(j, m, 1, magnetic, target, n)
    out.flags.writeable = False
    return out


def swap(spins, position, total=0):
    """Sparse change of recoupling basis exchanging two adjacent legs."""
    target = list(spins)
    target[position], target[position + 1] = target[position + 1], target[position]
    target = tuple(target)
    before, after = paths(spins, total), paths(target, total)
    lookup = {p: i for i, p in enumerate(after)}
    rows, cols, data = [], [], []
    for col, p in enumerate(before):
        if position == 0:
            q = (target[0], *p[1:])
            rows.append(lookup[q])
            cols.append(col)
            data.append(phase((spins[0] + spins[1] - p[1]) // 2))
            continue
        a = p[position - 1]
        c = p[position + 1]
        j, k = spins[position : position + 2]
        old = p[position]
        for new in range(abs(a - k), a + k + 1, 2):
            if not triangle(new, j, c):
                continue
            q = (*p[:position], new, *p[position + 1 :])
            value = (
                phase((j + k + old + new) // 2)
                * sqrt((old + 1) * (new + 1))
                * six_j(j, a, old, k, c, new)
            )
            if value:
                rows.append(lookup[q])
                cols.append(col)
                data.append(value)
    return target, sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(after), len(before))
    )


@lru_cache(maxsize=2048)
def pair_casimir(spins, first, second, total=0):
    """(J_first+J_second)^2 in a fixed total-spin multiplicity space."""
    order = list(range(len(spins)))
    current = spins
    transform = sparse.eye(len(paths(spins, total)), format="csr")
    for destination, leg in enumerate((first, second)):
        pos = order.index(leg)
        while pos > destination:
            current, step = swap(current, pos - 1, total)
            transform = step @ transform
            order[pos - 1], order[pos] = order[pos], order[pos - 1]
            pos -= 1
    eigenvalues = np.array([p[1] * (p[1] + 2) / 4 for p in paths(current, total)])
    return (transform.T @ sparse.diags(eigenvalues) @ transform).tocsr()


def density(spins, triples, total=0):
    """AL Q = (1/8) sum_{i<j<k} eps_ijk J_i.(J_j x J_k).

    i[(J_i+J_j)^2,(J_j+J_k)^2]/4 = J_i.(J_j x J_k).
    The factor 1/8 is 3!/48 in the ordered-triple AL definition.
    """
    dim = len(paths(spins, total))
    if len(spins) == 4 and total == 0:
        # Closure reduces all four triples to one Jacobi action. This avoids
        # any recoupling matrices, and costs O(dim) even for very large spins.
        signs = {t[:3]: t[3] for t in triples}
        sigma = (
            signs.get((0, 1, 2), 0)
            - signs.get((0, 1, 3), 0)
            + signs.get((0, 2, 3), 0)
            - signs.get((1, 2, 3), 0)
        )
        upper = []
        j1, j2, j3, j4 = (s / 2 for s in spins)
        for path in paths(spins)[1:]:
            a = path[1] / 2
            radicand = ((j1 + j2 + 1) ** 2 - a * a) * (a * a - (j1 - j2) ** 2)
            radicand *= ((j3 + j4 + 1) ** 2 - a * a) * (a * a - (j3 - j4) ** 2)
            upper.append(-1j * sigma * sqrt(max(0.0, radicand) / (4 * a * a - 1)) / 32)
        if dim < 2:
            return sparse.csr_matrix((dim, dim), dtype=np.complex128)
        upper = np.asarray(upper)
        return sparse.diags(
            (upper, upper.conj()), (1, -1), shape=(dim, dim), format="csr"
        )
    q = sparse.csr_matrix((dim, dim), dtype=np.complex128)
    for i, j, k, sign in triples:
        if sign and spins[i] and spins[j] and spins[k]:
            a = pair_casimir(spins, i, j, total)
            b = pair_casimir(spins, j, k, total)
            q += (1j * sign / 32) * (a @ b - b @ a)
    q = ((q + q.conj().T) * 0.5).tocsr()
    q.eliminate_zeros()
    return q


def spectral_volume(q):
    """Small-sector spectral reference, with backward-error zero detection."""
    a = q.toarray() if sparse.issparse(q) else np.asarray(q)
    if a.size == 0:
        return a.real
    values, vectors = np.linalg.eigh(a)
    threshold = (
        32 * np.finfo(float).eps * len(values) * np.max(np.abs(values), initial=0.0)
    )
    roots = np.sqrt(np.where(np.abs(values) > threshold, np.abs(values), 0.0))
    result = (vectors * roots) @ vectors.conj().T
    if np.max(np.abs(result.imag), initial=0.0) > 1e-11:
        raise NeuralqxArithmeticError(
            "The AL volume should be real in this recoupling convention."
        )
    return result.real
