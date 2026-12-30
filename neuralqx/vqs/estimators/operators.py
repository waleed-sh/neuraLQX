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


"""Operator-term normalization for estimator execution."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.jax.sharding.placement import cached_array
from neuralqx.jax.sharding.placement import model_layout
from neuralqx.jax.sharding.placement import replica_layout
from neuralqx.jax.sharding.placement import shared_operand
from neuralqx.operator import AbstractOperator
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import QuantumFluctuation
from neuralqx.operator import ScaledOperator
from neuralqx.operator import SumOfSquares
from neuralqx.operator import SumOperator
from neuralqx.operator._algebra import is_known_real_scalar
from neuralqx.operator.computational import estimator_operator
from neuralqx.operator.wrappers import PenaltyCost
from neuralqx.utils.errors import NeuralqxValueError


@dataclass(frozen=True, slots=True)
class OperatorTerm:
    """One independent operator term and its scalar coefficient."""

    operator: Any
    coefficient: Any = 1.0


def is_operator_sequence(operator: Any) -> bool:
    """Recognize explicit sequences and sums evaluated as independent squares."""
    return isinstance(operator, SumOfSquares) or (
        isinstance(operator, Sequence)
        and not isinstance(operator, (str, bytes, AbstractOperator))
    )


def mean_variance_loss(operator):
    """Recognise a shared parent in H + weight * Var(H), in either order.

    Identity is only a work-sharing hint. Separate equivalent operators take
    the general sequence path and retain their own matrix elements.
    """
    if not isinstance(operator, (list, tuple)) or len(operator) != 2:
        return None
    left, right = operator
    if type(left) is PenaltyCost:
        left, right = right, left
    if (
        isinstance(left, DiscreteOperator)
        and type(right) is PenaltyCost
        and type(right.operator) is QuantumFluctuation
        and right.operator.other is None
        and right.operator.operator is left
        # A non-Hermitian mean can use a separate adjoint estimator whose
        # finite-batch derivative differs from a direct pullback.
        and left.is_hermitian
        and not jnp.iscomplexobj(right.factor)
    ):
        return right.operator, right.factor
    return None


def as_operator_sequence(operator: Any) -> tuple[Any, ...]:
    """Normalize a user operator or operator sequence."""
    if is_operator_sequence(operator):
        operators = tuple(operator)
        if not operators:
            raise NeuralqxValueError(
                "Operator sequences must contain at least one operator."
            )
        return operators
    return (operator,)


def linear_operator_terms(operator: Any) -> tuple[OperatorTerm, ...]:
    """Flatten user operator sequences and ``SumOperator`` wrappers into terms."""
    terms: list[OperatorTerm] = []
    for item in as_operator_sequence(operator):
        terms.extend(_linear_operator_terms(item, coefficient=1.0))
    return tuple(terms)


def discrete_linear_terms(operator: Any) -> tuple[OperatorTerm, ...] | None:
    """Return flattened terms when every term has padded discrete connections."""
    terms = linear_operator_terms(operator)
    if all(isinstance(term.operator, DiscreteOperator) for term in terms):
        return terms
    return None


def squared_operator_parents(operator: Any) -> tuple[Any, ...] | None:
    """Return whole parents of a pure sum of squares, preserving its boundaries.

    Accept the built-in marker, SumOfSquares, and nested explicit sequences.
    A sum inside a parent is never flattened across the outer square.
    """
    from neuralqx.operator import Squared

    if type(operator) is Squared:
        return (estimator_operator(operator.operator),)
    if type(operator) is SumOfSquares:
        return tuple(estimator_operator(parent) for parent in operator.operators)
    if is_operator_sequence(operator):
        parents = []
        for item in operator:
            group = squared_operator_parents(item)
            if group is None:
                return None
            parents.extend(group)
        return tuple(parents) if parents else None
    return None


def sequence_is_hermitian(operator: Any) -> bool:
    """Return whether all terms in an operator sequence are Hermitian."""
    return all(
        bool(getattr(term.operator, "is_hermitian", False))
        and is_known_real_scalar(term.coefficient)
        for term in linear_operator_terms(operator)
    )


def needs_nodal_residual(vstate, operator):
    """Require output coverage for squared actions of projected wavefunctions.

    Born sampling cannot see an excluded basis state even when the action
    reaches it. Use auxiliary output proposals for these norms. Diagonal
    actions preserve support and keep their inexpensive ordinary estimator.
    """
    if not getattr(getattr(vstate, "framework", None), "has_projector", False):
        return False
    from neuralqx.operator import Squared

    for term in linear_operator_terms(operator):
        op = term.operator
        if isinstance(op, PenaltyCost):
            if needs_nodal_residual(vstate, op.cost_operator):
                return True
        elif isinstance(op, Squared) and not getattr(op.operator, "is_diagonal", False):
            return True
    return False


def _unit_weights(coefficients, layout):
    """Split a shared immutable vector once, preserving the original weak promotion."""
    weights = coefficients if layout is None else shared_operand(coefficients, layout)
    return tuple(1.0 * weights[i] for i in range(len(weights)))


def _linear_operator_terms(
    operator: Any, *, coefficient: Any
) -> tuple[OperatorTerm, ...]:
    if is_operator_sequence(operator):
        return tuple(
            term
            for item in as_operator_sequence(operator)
            for term in _linear_operator_terms(item, coefficient=coefficient)
        )
    if isinstance(operator, ScaledOperator):
        scale = operator.coefficient
        if jax.device_count() > 1 and (layout := model_layout()) is not None:
            scale = shared_operand(scale, layout)
        return _linear_operator_terms(
            operator.operator, coefficient=coefficient * scale
        )
    if isinstance(operator, SumOperator):
        coefficients = jnp.asarray(operator.coefficients)
        layout = model_layout() if jax.device_count() > 1 else None
        unit = (
            jax.device_count() > 1
            and type(coefficient) is float
            and coefficient == 1.0
            and (layout is not None or replica_layout() is not None)
        )
        if unit:
            coefficients = cached_array(coefficients, layout, _unit_weights)
        elif layout is not None:
            coefficients = shared_operand(coefficients, layout)
        terms: list[OperatorTerm] = []
        for idx, child in enumerate(operator.operators):
            child_coeff = (
                coefficients[idx]
                if unit
                else jnp.asarray(coefficient) * coefficients[idx]
            )
            terms.extend(_linear_operator_terms(child, coefficient=child_coeff))
        return tuple(terms)
    return (OperatorTerm(estimator_operator(operator), coefficient),)


__all__ = [
    "OperatorTerm",
    "as_operator_sequence",
    "discrete_linear_terms",
    "is_operator_sequence",
    "linear_operator_terms",
    "sequence_is_hermitian",
    "squared_operator_parents",
]
