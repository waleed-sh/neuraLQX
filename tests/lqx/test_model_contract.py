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


"""Lazy selections, domain consistency and the order of local quantum constraints."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.lqx import LQXModel
from neuralqx.operator import Squared
from neuralqx.operator import VertexSum
from tests.operators.prebuilt.reference import dense_rows
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.operators.reference import matrices

PROPERTIES = (
    "euclidean_constraint",
    "lorentzian_constraint",
    "curvature_constraint",
    "area",
    "volume",
    "holonomy",
    "mass",
    "constraint",
    "quadratic_constraint",
)


@pytest.mark.parametrize("name", PROPERTIES)
def test_property_selection_can_be_reset_and_rejects_another_domain_atomically(name):
    a, b, _ = matrices()
    model = LQXModel(a.hilbert)
    with pytest.raises(
        NotImplementedError,
        match="constraint" if name == "quadratic_constraint" else name,
    ):
        getattr(model, name)
    setattr(model, name, a)
    assert getattr(model, name) is a
    for invalid, error in [
        (object(), TypeError),
        (MatrixRows(levels(2), jnp.eye(2)), ValueError),
    ]:
        with pytest.raises(error):
            setattr(model, name, invalid)
        assert getattr(model, name) is a
    setattr(model, name, b)
    assert getattr(model, name) is b
    setattr(model, name, None)
    with pytest.raises(NotImplementedError):
        getattr(model, name)


@pytest.mark.parametrize("alternative", [False, True])
@pytest.mark.parametrize("vertices", [1, 2])
def test_local_constraint_squares_group_nonnormal_complex_components_before_squaring(
    vertices, alternative
):
    a, b, c = matrices()
    model = LQXModel(a.hilbert)
    # Complex coefficients detect conjugating the wrong factor. A shared
    # vertex interferes, while an independent vertex contributes incoherently.
    model.euclidean_constraint = model.sum_constraint_terms({"v": 1j * a + 0.4 * b})
    terms = {"v": -0.7 * c}
    expected = [1j * A + 0.4 * B - 0.7 * C]
    if vertices == 2:
        terms["w"] = a - b
        expected.append(A - B)
    model.lorentzian_constraint = model.sum_constraint_terms(terms)
    np.testing.assert_allclose(dense_rows(model.constraint), sum(expected), atol=6e-7)
    for vertex, ref in zip(terms, expected, strict=True):
        np.testing.assert_allclose(
            dense_rows(model.get_constraint_terms()[vertex]), ref, atol=6e-7
        )
    squared = model.get_quadratic_constraint(alternative=alternative)
    parents = (squared.operator,) if vertices == 1 else squared.operators
    arrays = [dense_rows(p) for p in parents]
    obs = sum(m.conj().T @ m for m in arrays)
    target = sum(m.conj().T @ m if alternative else m @ m.conj().T for m in expected)
    np.testing.assert_allclose(obs, target, atol=4e-6)
    assert np.linalg.eigvalsh(obs).min() > -1e-5


def test_cache_dependencies_change_only_with_the_observable_they_derive_from():
    a, b, c = matrices()

    class Model(LQXModel):
        def get_euclidean_constraint(self):
            return a

        def get_lorentzian_constraint(self):
            return b

    m = Model(a.hilbert)
    first, quadratic = m.constraint, m.quadratic_constraint
    assert (m.constraint is first) and (m.quadratic_constraint is quadratic)
    m.area = c
    m.curvature_constraint = c
    assert m.constraint is first and m.quadratic_constraint is quadratic
    m.constraint = c
    assert m.quadratic_constraint is not quadratic
    m.quadratic_constraint = Squared(a)
    m.lorentzian_constraint = c
    np.testing.assert_allclose(dense_rows(m.constraint), A + C, atol=4e-7)
    m.lorentzian_constraint = None
    np.testing.assert_allclose(dense_rows(m.constraint), A + B, atol=4e-7)
    assert m.area is c and m.curvature_constraint is c


def test_zero_weights_and_empty_vertex_sets_have_zero_action():
    a, b, _ = matrices()
    m = LQXModel(a.hilbert)
    m.constraint = m.sum_constraint_terms({})
    assert m.get_constraint_terms() == {}
    np.testing.assert_array_equal(dense_rows(m.quadratic_constraint.operator), 0)
    m.constraint = 2 * VertexSum((a, b), vertices=(0, 1), coefficients=(0, 1))
    terms = m.get_constraint_terms()
    assert set(terms) == {1}
    np.testing.assert_allclose(dense_rows(terms[1]), 2 * B)
    m.euclidean_constraint = a
    m.lorentzian_constraint = m.sum_constraint_terms({1: b})
    with pytest.raises(ValueError, match="vertex"):
        m.get_quadratic_constraint()
    with pytest.raises(TypeError):
        m.get_quadratic_constraint(alternative=1)


def test_user_factory_errors_propagate_and_otherwise_available_components_survive():
    a, _, _ = matrices()

    class Nested(LQXModel):
        def get_euclidean_constraint(self):
            return self.volume

    class Invalid(LQXModel):
        def get_volume(self):
            return 42

    with pytest.raises(NotImplementedError, match="volume"):
        _ = Nested(a.hilbert).constraint
    with pytest.raises(TypeError, match="volume"):
        _ = Invalid(a.hilbert).volume
    with pytest.raises(TypeError):
        LQXModel(object())
    with pytest.raises(ValueError, match="graph"):
        LQXModel(a.hilbert, levels(4).graph)
    m = LQXModel(a.hilbert)
    with pytest.raises(NotImplementedError):
        _ = m.gauge_dimensions
    m.lorentzian_constraint = a
    assert m.constraint is a
    with pytest.raises(TypeError):
        m.euclidean_constraint = Squared(a)
    with pytest.raises(TypeError):
        m.sum_constraint_terms({1: Squared(a)})
