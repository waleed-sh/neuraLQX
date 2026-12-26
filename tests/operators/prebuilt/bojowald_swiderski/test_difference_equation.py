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


"""Radial difference equation and its matrix adjoint."""

from itertools import product

import numpy as np
import pytest

from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert.u1 import U1Hilbert
from neuralqx.lqx import LqxSphericalBojowaldSwiderski
from neuralqx.operator.prebuilt import bojowald_swiderski as bs

from ...precision import assert_close
from ..reference import assert_adjoint_rows


def spherical_reference(operator, state):
    """Evaluate the 19 difference-equation branches with scalar NumPy arithmetic."""
    s = operator._stencil
    delta, gamma = operator.delta, operator.immirzi
    sign = 1 if operator.adjoint_kernel else -1
    state = np.asarray(state)
    period, start = operator.hilbert.local_size, operator.hilbert.q_min

    def shift(changes):
        result = state.copy()
        for index, amount in changes:
            result[index] = (result[index] + sign * amount - start) % period + start
        return result

    def dx(x):
        k = x[s.idx_km] + x[s.idx_kp]
        return abs(x[s.idx_mu]) * (np.sqrt(abs(k + 1)) - np.sqrt(abs(k - 1)))

    def phi(x):
        return np.clip(x[s.idx_mu] / (delta / 2), -1, 1) * np.sqrt(
            abs(x[s.idx_km] + x[s.idx_kp])
        )

    targets, mels = [], []
    for amount in (2 * delta, -2 * delta):
        target = shift([(s.idx_mu, amount)])
        targets.append(target)
        mels.append(dx(state if operator.adjoint_kernel else target))
    targets.append(state)
    mels.append((-2 - 4 * gamma**2 * delta**2) * dx(state))
    for edge, mus in (
        (s.idx_kp, (s.idx_mu, s.idx_mu_p)),
        (s.idx_km, (s.idx_mu_m, s.idx_mu)),
    ):
        for dk, d1, d2 in product((1, -1), repeat=3):
            target = shift(
                [
                    (edge, dk * delta),
                    (mus[0], d1 * (delta // 2)),
                    (mus[1], d2 * (delta // 2)),
                ]
            )
            targets.append(target)
            mels.append(dk * d2 * phi(state if operator.adjoint_kernel else target))
    return np.asarray(targets), np.asarray(mels)


@pytest.mark.parametrize("delta", [2, 4])
def test_spherical_difference_equation_geometry_and_adjoint(delta):
    graph = HalfLadderGraph(5)
    hilbert = U1Hilbert(graph, cutoff=3)
    rng = np.random.default_rng(23)
    states = np.concatenate(
        (rng.integers(-3, 4, (3, hilbert.size)), np.zeros((1, hilbert.size), dtype=int))
    )
    for vertex in (graph.vertices_k[1], graph.vertices_k[2], graph.vertices_k[-2]):
        op = bs.BojowaldSwiderskiVertexConstraintOperator(
            hilbert, vertex, delta=delta, immirzi=0.7, include_gamma_terms=False
        )
        for operator in (op, op.adjoint):
            xp, mels = operator.get_conn_padded(states, use_streaming=False)
            for i, state in enumerate(states):
                expected_xp, expected_mels = spherical_reference(operator, state)
                np.testing.assert_array_equal(xp[i], expected_xp)
                assert_close(mels[i], expected_mels, atol=1e-12)
        full = bs.BojowaldSwiderskiVertexConstraintOperator(
            hilbert, vertex, delta=delta, outer_km_constant=2, outer_kp_constant=-1
        )
        assert_adjoint_rows(full, states)
        s = full._stencil
        ex = bs.SphericalExOperator(hilbert, vertex, gamma=0.7)
        volume = bs.SphericalVolumeOperator(hilbert, vertex, shift=1)
        k = states[:, s.idx_km] + states[:, s.idx_kp]
        assert_close(ex.get_conn_padded(states, use_streaming=False)[1][:, 0], 0.35 * k)
        assert_close(
            volume.get_conn_padded(states, use_streaming=False)[1][:, 0],
            np.abs(states[:, s.idx_mu]) * np.sqrt(np.abs(k + 1)),
        )
    for invalid in (0, 1, 2.5, True):
        with pytest.raises(ValueError, match="positive even integer"):
            LqxSphericalBojowaldSwiderski(hilbert, delta=invalid)
        with pytest.raises(ValueError, match="positive even integer"):
            bs.BojowaldSwiderskiVertexConstraintOperator(
                hilbert, graph.vertices_k[2], delta=invalid
            )
