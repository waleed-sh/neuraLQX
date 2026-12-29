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


"""A callable must return one decision for each state in the batch."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.utils.errors import NeuralqxValueError


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
def test_scalar_reduction_cannot_accept_an_invalid_row_or_an_entire_draw(triangle):
    predicate = CallableDiscreteConstraint(lambda x: x.sum() == 1, name="unit charge")
    sector = HomogeneousHilbert(triangle, (0, 1), constraint=predicate)
    rows = jnp.array([[1, 0, 0], [0, 0, 0]])

    # This predicate is meaningful for a single state but drops every batch axis.
    np.testing.assert_array_equal(jax.jit(jax.vmap(predicate))(rows), [True, False])
    for evaluate in (predicate, sector.is_valid, jax.jit(sector.is_valid)):
        with pytest.raises(NeuralqxValueError) as error:
            evaluate(rows)
        message = str(error.value)
        assert "unit charge" in message and "shape ()" in message and "(2,)" in message

    with pytest.raises(NeuralqxValueError, match="mask shape"):
        sector.random_state(jax.random.key(42), 2)


@pytest.mark.jaxjit
@pytest.mark.parametrize("shape", [(3,), (2, 1), (2, 3, 1), (3, 2)])
def test_wrong_batch_axes_fail_before_broadcasting_even_inside_vmap(shape):
    predicate = CallableDiscreteConstraint(lambda x: jnp.ones(shape, dtype=bool))
    rows = jnp.zeros((4, 2, 3, 5))
    with pytest.raises(NeuralqxValueError) as error:
        jax.jit(jax.vmap(predicate))(rows)
    assert f"shape {shape}" in str(error.value)
    assert "expected (2, 3)" in str(error.value)


@pytest.mark.jaxjit
def test_callable_preserves_batch_axes_and_boolean_coercion_without_effects():
    predicate = CallableDiscreteConstraint(lambda x: x[..., 0])
    rows = jnp.arange(12).reshape(2, 3, 2)
    for states in (rows, rows[0], rows[0, 0], rows[:, :0]):
        mask = jax.jit(predicate)(states)
        assert mask.dtype == jnp.bool_
        assert mask.shape == states.shape[:-1]
        np.testing.assert_array_equal(mask, states[..., 0] != 0)
    assert not jax.make_jaxpr(predicate)(rows).effects

    # Python sequences must still be passed through to the original callable.
    sequence = CallableDiscreteConstraint(lambda x: [row[0] for row in x])
    np.testing.assert_array_equal(sequence([[1, 0], [0, 1]]), [True, False])
