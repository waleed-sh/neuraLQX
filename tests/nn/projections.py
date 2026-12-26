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


"""Basis actions of simple Hermitian projectors."""

import jax.numpy as jnp
import numpy as np

from neuralqx.nn import projectors


class Reversal(projectors.RowProjector, register=False):
    parity: int = projectors.field(static=True, default=1)

    def connections(self, states):
        # The zero coefficient has deliberately invalid labels. Its ket contributes nothing.
        rows = jnp.stack(
            (states, states[..., ::-1], jnp.full_like(states, 99)), axis=-2
        )
        coefficients = jnp.broadcast_to(
            jnp.array([0.5, 0.5 * self.parity, 0.0]), rows.shape[:-1]
        )
        return rows, coefficients


class PhaseFlip(projectors.RowProjector, register=False):
    """Project the first spin onto (|0> + exp(i theta)|1>) / sqrt(2)."""

    angle: float = 0.73

    def connections(self, states):
        x = states[..., 0]
        flip = states.at[..., 0].set(1 - x)
        cross = jnp.exp(1j * self.angle * (2 * x - 1))
        return jnp.stack((states, flip), axis=-2), 0.5 * jnp.stack(
            (jnp.ones_like(cross), cross), axis=-1
        )


def projector_for(kind, sites, chunk=None):
    if kind == "nonvacuum":
        return projectors.NonVacuum()
    if kind == "selected":
        return projectors.NonVacuum(vacuum=np.arange(sites) % 2)
    if kind == "phase":
        return PhaseFlip(evaluation_chunk_size=chunk)
    return Reversal(parity={"even": 1, "odd": -1}[kind], evaluation_chunk_size=chunk)


def projection_matrix(states, kind):
    size = len(states)
    if kind == "plain":
        return np.eye(size)
    if kind == "nonvacuum":
        return np.diag(np.any(states != 0, axis=-1).astype(float))
    if kind == "selected":
        return np.diag(
            np.any(states != np.arange(states.shape[1]) % 2, axis=-1).astype(float)
        )
    if kind == "phase":
        spin = np.array([1, np.exp(0.73j)]) / np.sqrt(2)
        return np.kron(np.outer(spin, spin.conj()), np.eye(size // 2))
    ranks = {tuple(row): i for i, row in enumerate(states)}
    reversal = np.eye(size)[[ranks[tuple(row[::-1])] for row in states]]
    return (np.eye(size) + (1 if kind == "even" else -1) * reversal) / 2
