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


"""Enumerate, mask and index the padded coupling paths of one spin sector."""

import jax.numpy as jnp

from .wigner import triangle


def path_shape(cutoff, degree, total):
    """Rectangular padding of one sector, never of the spin-sector product."""
    if degree <= 2:
        return ()
    return (
        *((min(k, degree - k) * cutoff + total) // 2 + 1 for k in range(2, degree - 1)),
        total + 1,
    )


def path_basis(spins, cutoff, total):
    """Return padded left-associated coupling paths and their admissibility mask."""
    degree = len(spins)
    shape = path_shape(cutoff, degree, total)
    if degree == 0:
        return jnp.empty((1, 0), dtype=jnp.int32), jnp.asarray([total == 0])
    if degree == 1:
        return jnp.asarray(spins)[None, :], jnp.asarray([spins[0] == total])
    if degree == 2:
        basis = jnp.stack((spins[0], jnp.asarray(total, dtype=spins.dtype)))[None, :]
        return basis, jnp.asarray([triangle(spins[0], spins[1], total)])
    indices = jnp.indices(shape, dtype=jnp.int32).reshape((len(shape), -1)).T
    parity = jnp.cumsum(spins) % 2
    columns = [jnp.full((len(indices),), spins[0])]
    for i in range(degree - 3):
        columns.append(parity[i + 1] + 2 * indices[:, i])
    if degree > 2:
        columns.append(spins[-1] - total + 2 * indices[:, -1])
    columns.append(jnp.full((len(indices),), total))
    basis = jnp.stack(columns, axis=-1)
    good = jnp.ones((len(indices),), dtype=bool)
    previous = 0
    for i in range(degree):
        good &= triangle(previous, spins[i], basis[:, i])
        previous = basis[:, i]
    return basis, good


def path_index(spins, basis, cutoff, total):
    """Map doubled channel labels to flat slots in the padded basis.

    The returned mask checks parity and bounds for the index digits.
    The caller checks physical admissibility against the sector basis.
    """
    shape = path_shape(cutoff, len(spins), total)
    index, good = (
        jnp.zeros(basis.shape[:-1], dtype=jnp.int32),
        jnp.ones(basis.shape[:-1], dtype=bool),
    )
    parity = jnp.cumsum(spins) % 2
    for i, size in enumerate(shape):
        raw = (
            (basis[..., i + 1] - parity[i + 1])
            if i < len(shape) - 1
            else (basis[..., -2] - spins[-1] + total)
        )
        digit = raw // 2
        good &= (raw % 2 == 0) & (digit >= 0) & (digit < size)
        index = index * size + jnp.clip(digit, 0, size - 1)
    return index, good
