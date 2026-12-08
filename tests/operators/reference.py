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


"""Finite complex matrices and a user-defined row kernel for serial operator tests."""

import jax.numpy as jnp
import numpy as np

from neuralqx.graph import Graph
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.operator import ComputationalOperator
from neuralqx.utils.struct import field


def levels(size=3):
    graph = Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    return HomogeneousDiscreteHilbert(graph, LocalRange(0, 1, size))


# Noncommuting, nonnormal matrices with complex phases, a shared transition,
# a zero row in B, and different row and column sums.
A = np.array([[1, 1j, 0], [2 - 1j, -1, 0.5], [0, 0, 0.25j]])
B = np.array([[0, 1, -0.5j], [0, 0, 0], [-1j, 2, 1]])
C = np.array([[2, 0.5j, 0], [-0.5j, 1, 0.25], [0, 0.25, 3]])


class MatrixRows(ComputationalOperator):
    """Supply one matrix row using only the required single-state user kernel."""

    matrix: object
    hermitian: bool = field(static=True, default=False)

    @property
    def dtype(self):
        return self.matrix.dtype

    @property
    def is_hermitian(self):
        return self.hermitian

    @property
    def max_conn_size(self):
        return self.matrix.shape[1]

    @property
    def adjoint(self):
        return self.replace(matrix=self.matrix.conj().T)

    def _get_conn_padded_kernel(self, state):
        weights = self.matrix[state[0]]
        labels = jnp.arange(self.max_conn_size, dtype=state.dtype)[:, None]
        return jnp.where(weights[:, None] != 0, labels, state), weights


def matrices():
    h = levels()
    return tuple(MatrixRows(h, jnp.asarray(m), hermitian=(m is C)) for m in (A, B, C))


def assemble(targets, weights, dimension):
    """Sum every path ending at a given ket; preserve arbitrary leading axes."""
    weights = np.asarray(weights)
    labels = np.asarray(targets)[..., 0]
    rows = np.zeros((*weights.shape[:-1], dimension), dtype=weights.dtype)
    for i in np.ndindex(weights.shape[:-1]):
        active = weights[i] != 0
        np.add.at(rows[i], labels[i][active], weights[i][active])
    return rows
