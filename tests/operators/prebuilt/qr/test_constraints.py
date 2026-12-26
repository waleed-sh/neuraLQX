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


"""Flux, ladder shifts and the independently assembled constraint matrices."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert.u1 import U1Hilbert
from neuralqx.lqx import LqxQR
from neuralqx.operator.prebuilt import qr

from ...precision import assert_close
from ..reference import dense_rows
from ..reference import star


@pytest.mark.parametrize("step", [1, 0.5])
def test_qr_dense_constraints_match_flux_holonomy_expressions(step):
    hilbert = U1Hilbert(star(), cutoff=1, step=step, positive_qn=True)
    states = np.asarray(hilbert.all_states(), dtype=float)
    lookup = {tuple(state): i for i, state in enumerate(states)}
    shifts = []
    for site in range(3):
        shift = np.zeros((len(states), len(states)))
        for row, state in enumerate(states):
            target = state.copy()
            target[site] += step
            if tuple(target) in lookup:
                shift[row, lookup[tuple(target)]] = 1
        shifts.append(shift)
    gamma, lapse, power = 0.7, 1.3, 0.25
    expected_e = np.zeros_like(shifts[0])
    expected_l = np.zeros_like(shifts[0])
    inverse = np.divide(1.0, states, out=np.zeros_like(states), where=states != 0)
    for a, b, z in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
        f = np.diag((states[:, a] * states[:, b] * inverse[:, z]) ** power)
        expected_e += (
            lapse
            / (4 * gamma**2)
            * f
            @ (shifts[a] - shifts[a].T)
            @ (shifts[b] - shifts[b].T)
            @ f
        )
    for a in range(3):
        b, c = [i for i in range(3) if i != a]
        g = np.diag(
            states[:, a] ** (3 / 8)
            * inverse[:, b] ** (1 / 8)
            * inverse[:, c] ** (1 / 8)
        )
        d = g @ (0.5 * np.eye(len(states)) - 0.25 * (shifts[a] + shifts[a].T)) @ g
        expected_l -= 16 * (1 + gamma**2) / gamma**2 * (d @ d)
    model = LqxQR(hilbert)
    actual_e = dense_rows(
        model.get_euclidean_constraint(lapse=lapse, power=power, immirzi=gamma)
    )
    actual_l = dense_rows(model.get_lorentzian_constraint(immirzi=gamma))
    standalone_e = qr.QREuclideanConstraintOperator(
        hilbert, lapse=lapse, power=power, immirzi=gamma
    )
    assert_close(dense_rows(standalone_e), expected_e, atol=1e-12)
    assert_close(actual_e, expected_e, atol=1e-12)
    assert_close(actual_l, expected_l, atol=1e-12)
    assert_close(actual_e, actual_e.T, atol=1e-12)
    assert_close(actual_l, actual_l.T, atol=1e-12)
    assert np.linalg.eigvalsh(actual_l).max() < 1e-10
    assert_close(
        dense_rows(model.total_constraint(lapse=lapse, power=power, immirzi=gamma)),
        expected_e + expected_l,
        atol=1e-12,
    )

    # Default properties use unit lapse and gamma. Assembly must preserve the
    # corrected positive Euclidean prefactor without a compensating minus sign.
    default_e = expected_e * gamma**2 / lapse
    default_l = expected_l * (2 * gamma**2 / (1 + gamma**2))
    default_total = model.constraint
    default_quadratic = model.quadratic_constraint
    assert_close(dense_rows(model.euclidean_constraint), default_e, atol=1e-12)
    assert_close(dense_rows(default_total), default_e + default_l, atol=1e-12)
    default_parent = dense_rows(default_quadratic.operator)
    assert_close(
        default_parent.conj().T @ default_parent,
        (default_e + default_l) @ (default_e + default_l).T,
        atol=1e-12,
    )

    # Replacing the components must invalidate both cached derived operators.
    # The Euclidean-Lorentzian cross terms detect a relative sign error that
    # squaring the Euclidean term alone would hide.
    model.euclidean_constraint = standalone_e
    model.lorentzian_constraint = model.get_lorentzian_constraint(immirzi=gamma)
    assert model.constraint is not default_total
    assert model.quadratic_constraint is not default_quadratic
    expected_total = expected_e + expected_l
    assert_close(dense_rows(model.constraint), expected_total, atol=1e-12)
    assert_close(dense_rows(model.get_constraint()), expected_total, atol=1e-12)
    assert_close(
        dense_rows(model.get_constraint_terms()[None]), expected_total, atol=1e-12
    )
    for alternative in (False, True):
        parent = dense_rows(
            model.get_quadratic_constraint(alternative=alternative).operator
        )
        assert_close(
            parent.conj().T @ parent, expected_total @ expected_total.T, atol=1e-12
        )
    wrong_total = -expected_e + expected_l
    assert not np.allclose(
        expected_total @ expected_total.T, wrong_total @ wrong_total.T
    )

    for site, shift in enumerate(shifts):
        np.testing.assert_array_equal(dense_rows(model.creation(site)), shift)
        np.testing.assert_array_equal(dense_rows(model.annihilation(site)), shift.T)


def test_qr_flux_zero_inverse_and_invalid_domains():
    hilbert = U1Hilbert(star(), cutoff=1, positive_qn=True)
    states = jnp.asarray([[0, 1, 2], [1, 2, 0], [2, 0, 1]])
    for inverse in (False, True):
        op = qr.QRFluxOperator(hilbert, site=0, power=0.25, inverse=inverse)
        _, mels = jax.jit(
            lambda operator, x: operator.get_conn_padded(x, use_streaming=False)
        )(op, states)
        expected = np.array([0, 1, 2 ** (-0.25 if inverse else 0.25)])
        assert_close(np.asarray(mels)[:, 0], expected)
    for cls in (qr.QREuclideanConstraintOperator, qr.QRLorentzianConstraintOperator):
        with pytest.raises(ValueError, match="non-negative"):
            cls(U1Hilbert(star(), cutoff=1))
        with pytest.raises(ValueError, match="gauge_dimensions=1"):
            cls(U1Hilbert(star(), cutoff=1, positive_qn=True, gauge_dimensions=3))
    with pytest.raises(ValueError, match="non-negative"):
        qr.QRFluxOperator(U1Hilbert(star(), cutoff=1), site=0, power=0.25)
    for invalid in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="positive integer"):
            qr.QRCreationOperator(hilbert, site=0, n=invalid)
