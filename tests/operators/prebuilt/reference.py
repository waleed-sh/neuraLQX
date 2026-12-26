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


"""Small embedded graphs and direct accumulation of physical matrix elements."""

import numpy as np

from neuralqx.graph import Graph

from ..precision import assert_close


def star(planar=False):
    return Graph(
        [
            ((0, 0, 0), (1, 0, 0)),
            ((0, 0, 0), (0, 1, 0)),
            ((0, 0, 0), (-1, -1, 0) if planar else (0, 0, 1)),
        ],
        is_planar=planar,
    )


def two_loops():
    c, a, b, d, e = (0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)
    return Graph([(c, a), (a, b), (b, c), (c, d), (d, e), (e, c)], is_planar=True)


def tetrahedron():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    return Graph(
        [(vertices[a], vertices[b]) for a in range(4) for b in range(a + 1, 4)],
        is_planar=False,
    )


def dense_rows(operator):
    states = np.asarray(operator.hilbert.all_states())
    lookup = {tuple(state): i for i, state in enumerate(states)}
    targets, amplitudes = operator.get_conn_padded(states, use_streaming=False)
    matrix = np.zeros((len(states), len(states)), dtype=np.asarray(amplitudes).dtype)
    for row, (xp, mels) in enumerate(
        zip(np.asarray(targets), np.asarray(amplitudes), strict=True)
    ):
        for target, mel in zip(xp, mels, strict=True):
            matrix[row, lookup[tuple(target)]] += mel
    return matrix


def assert_adjoint_rows(operator, states):
    """Check all forward and reverse branches, including coincident targets."""
    for forward, adjoint in (
        (operator, operator.adjoint),
        (operator.adjoint, operator),
    ):
        for state in states:
            targets, amplitudes = forward.get_conn_padded(state, use_streaming=False)
            targets, amplitudes = np.asarray(targets), np.asarray(amplitudes)
            back, reverse_amplitudes = adjoint.get_conn_padded(
                targets, use_streaming=False
            )
            reverse = np.sum(
                np.where(
                    np.all(np.asarray(back) == state, axis=-1), reverse_amplitudes, 0
                ),
                axis=-1,
            )
            sums = np.sum(
                np.where(
                    np.all(targets[:, None, :] == targets[None, :, :], axis=-1),
                    amplitudes[None, :],
                    0,
                ),
                axis=-1,
            )
            assert_close(sums, np.conjugate(reverse), atol=1e-11, rtol=1e-11)
