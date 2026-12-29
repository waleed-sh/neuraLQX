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


"""Public quantum moment definitions and validation."""

import numpy as np
import pytest

import jax
import neuralqx as nqx
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.operators.reference import matrices

QF = nqx.operator.QuantumFluctuation


def test_fluctuations_are_measurements_with_ordered_adjoint_and_static_options():
    a, b, c = matrices()
    variance = QF(a)
    assert variance.is_hermitian and variance.adjoint is variance
    assert variance.hilbert is a.hilbert
    assert not hasattr(variance, "get_conn_padded")
    pair = QF(a, b)
    assert not pair.is_hermitian
    np.testing.assert_allclose(pair.adjoint.operator.matrix, B.conj().T)
    np.testing.assert_allclose(pair.adjoint.other.matrix, A.conj().T)
    sym = QF(c, c, symmetrized=True)
    assert sym.is_hermitian
    assert jax.tree.structure(sym) != jax.tree.structure(QF(c, c))
    assert jax.tree.structure(variance) != jax.tree.structure(QF(a, assume_full_support=True))
    assert (0.25 * variance).cost_operator is variance
    assert (variance * 0.25).factor == 0.25


def test_invalid_actions_and_ambiguous_options_fail_at_construction():
    a, b, _ = matrices()
    with pytest.raises(NeuralqxValueError, match="same Hilbert"):
        QF(a, MatrixRows(levels(2), np.eye(2)))
    with pytest.raises(NeuralqxValueError, match="two actions"):
        QF(a, symmetrized=True)
    with pytest.raises(NeuralqxTypeError, match="booleans"):
        QF(a, b, symmetrized="no")
    with pytest.raises(NeuralqxValueError, match="Hermitian"):
        QF(a, b, assume_full_support=True)
    for nonlinear in (QF(a), nqx.operator.PenaltyCost(b)):
        with pytest.raises(NeuralqxTypeError, match="linear"):
            QF(a, nonlinear)
