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


"""Evaluate triangle rules, phases and Wigner 6j symbols for doubled-spin labels."""

import jax.numpy as jnp
import numpy as np


def triangle(a, b, c):
    return (
        (a >= 0)
        & (b >= 0)
        & (c >= 0)
        & (abs(a - b) <= c)
        & (c <= a + b)
        & ((a + b + c) % 2 == 0)
    )


def phase(n):
    return 1 - 2 * (n % 2)


def _six_j_half(a, b, c, d, e):
    # {a b c / d e 1/2}. Its Racah sum has one term, whose factorial
    # ratios cancel to these linear factors. Labels remain doubled integers.
    p, q = jnp.maximum(a, e), jnp.maximum(b, d)
    numerator = jnp.where(
        (a - e) == (b - d),
        (p + q - c) * (p + q + c + 2.0),
        (c + p - q + 1.0) * (c - p + q + 1.0),
    )
    valid = (
        triangle(a, b, c) & triangle(a, e, 1) & triangle(d, b, 1) & triangle(d, e, c)
    )
    value = phase((jnp.maximum(a + b, d + e) + c) // 2) * jnp.sqrt(
        jnp.maximum(numerator, 0) / jnp.maximum(4.0 * p * (p + 1) * q * (q + 1), 1)
    )
    return jnp.where(valid, value, 0.0)


def six_j(a, b, c, d, e, f, logs, *, max_terms=4):
    """Evaluate Racah's formula with one spin at most 3/2 and broadcast the other labels."""
    # Tetrahedral symmetries put a statically known fundamental spin last.
    for label, permuted in (
        (f, (a, b, c, d, e)),
        (d, (b, c, a, e, f)),
        (b, (d, c, e, a, f)),
        (a, (e, c, d, b, f)),
        (c, (e, a, f, b, d)),
        (e, (a, c, b, d, f)),
    ):
        if isinstance(label, (int, np.integer)) and label == 1:
            return _six_j_half(*permuted)
    triangles = ((a, b, c), (a, e, f), (d, b, f), (d, e, c))
    valid, delta = jnp.asarray(True), jnp.asarray(0.0)

    def lf(n):
        return logs[jnp.clip(n, 0, len(logs) - 1)]

    for x, y, z in triangles:
        valid = valid & triangle(x, y, z)
        delta = (
            delta
            + lf((x + y - z) // 2)
            + lf((x - y + z) // 2)
            + lf((-x + y + z) // 2)
            - lf((x + y + z) // 2 + 1)
        )
    lower = ((a + b + c) // 2, (a + e + f) // 2, (d + b + f) // 2, (d + e + c) // 2)
    upper = ((a + b + d + e) // 2, (a + c + d + f) // 2, (b + c + e + f) // 2)
    lo = jnp.maximum(jnp.maximum(lower[0], lower[1]), jnp.maximum(lower[2], lower[3]))
    hi = jnp.minimum(jnp.minimum(upper[0], upper[1]), upper[2])
    z = lo[..., None] + jnp.arange(max_terms)
    exponent = delta[..., None] / 2 + lf(z + 1)
    for x in lower:
        exponent = exponent - lf(z - jnp.asarray(x)[..., None])
    for x in upper:
        exponent = exponent - lf(jnp.asarray(x)[..., None] - z)
    return jnp.sum(
        jnp.where(
            valid[..., None] & (z <= hi[..., None]), phase(z) * jnp.exp(exponent), 0.0
        ),
        axis=-1,
    )
