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


"""Composed constraints check each child's compatibility when attached."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import AbstractConstraint
from neuralqx.hilbert import AbstractDiscreteConstraint
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import IdentityConstraint
from neuralqx.hilbert import LinearConstraint
from neuralqx.utils.errors import NeuralqxIndexError


@pytest.mark.installed_wheel
@pytest.mark.parametrize("factory", [HomogeneousHilbert, HeterogeneousHilbert])
def test_bad_site_rejected_in_any_position_and_at_any_depth(triangle, factory):
    bad = LinearConstraint.sum((3,), 0)
    always = IdentityConstraint()
    never = ~always
    base = factory(triangle, (0, 1))
    for expression in (
        ~bad,
        bad & never,
        never & bad,
        bad | always,
        always | bad,
        ~(always | (never & ~bad)),
    ):
        with pytest.raises(NeuralqxIndexError, match="out of range"):
            factory(triangle, (0, 1), constraint=expression)
        with pytest.raises(NeuralqxIndexError, match="out of range"):
            base.with_constraint(expression)


@pytest.mark.jaxjit
def test_child_validation_receives_the_space_once_before_evaluation(triangle):
    calls = []

    class FirstOccupied(AbstractDiscreteConstraint):
        def __hash__(self):
            return hash(type(self))

        def validate_hilbert(self, hilbert):
            calls.append(hilbert)

        def __call__(self, x):
            return x[..., 0] == 1

    class LastEmpty(AbstractConstraint):
        # The general constraint protocol supports composition without a
        # discrete compatibility hook.
        def __hash__(self):
            return hash(type(self))

        def __call__(self, x):
            return x[..., -1] == 0

    predicate = ~(LastEmpty() | ~FirstOccupied()) & IdentityConstraint()
    sector = HomogeneousHilbert(triangle, (0, 1), constraint=predicate)
    assert len(calls) == 1 and calls[0] is sector
    states = jnp.array([[1, 0, 1], [1, 1, 0], [0, 1, 1]])
    np.testing.assert_array_equal(jax.jit(sector.is_valid)(states), [True, False, False])
    assert len(calls) == 1
