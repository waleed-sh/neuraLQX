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


"""Bounded shift identities and generalized inverses of QR fluxes."""

import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt import qr


def domain(step, positive=True):
    return U1Hilbert(
        Graph([((0, 0, 0), (1, 0, 0))]), cutoff=2, step=step, positive_qn=positive
    )


@pytest.mark.parametrize("step", [1, 0.5])
@pytest.mark.parametrize("n", [1, 2, 4, 10])
def test_bounded_qr_shift_and_commutator_at_both_ends(step, n):
    h = domain(step)
    creation = qr.QRCreationOperator(h, site=0, n=n)
    annihilation = qr.QRAnnihilationOperator(h, site=0, n=n)
    expected = np.eye(h.local_size, k=n)
    np.testing.assert_array_equal(creation.to_dense(), expected)
    np.testing.assert_array_equal(annihilation.to_dense(), expected.T)
    np.testing.assert_array_equal(annihilation.adjoint.to_dense(), creation.to_dense())
    flux = qr.QRFluxOperator(h, site=0)
    # The forward row points to q+n*step, so [F,C] = -n*step*C.
    np.testing.assert_array_equal(
        ((flux @ creation) - (creation @ flux)).to_dense(), -n * step * expected
    )
    np.testing.assert_array_equal(
        ((creation @ annihilation) - (annihilation @ creation)).to_dense(),
        expected @ expected.T - expected.T @ expected,
    )


@pytest.mark.parametrize(
    "step,power,positive",
    [(1, 1, False), (1, 2, False), (0.5, 1, False), (0.5, 0.75, True), (1, 0, True)],
)
def test_flux_and_generalized_inverse_agree_with_spectral_calculus(
    step, power, positive
):
    h = domain(step, positive)
    q = h.q_min + step * np.arange(h.local_size)
    powered = qr.QRFluxOperator(h, site=0, power=power)
    inverse = qr.QRFluxOperator(h, site=0, power=power, inverse=True)
    ref = q**power
    reverse = np.zeros_like(ref, dtype=float)
    reverse[q != 0] = (1 / q[q != 0]) ** power
    np.testing.assert_allclose(powered.to_dense(), np.diag(ref), atol=5e-7)
    np.testing.assert_allclose(inverse.to_dense(), np.diag(reverse), atol=5e-7)
    np.testing.assert_allclose(
        (powered @ inverse).to_dense(), np.diag((q != 0).astype(float)), atol=6e-7
    )
