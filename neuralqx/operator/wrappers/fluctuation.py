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


"""Connected quantum moments evaluated on a common variational state."""

from __future__ import annotations

from functools import cached_property

import jax
from neuralqx.operator._algebra import is_scalar_like
from neuralqx.operator.abstract import AbstractOperator
from neuralqx.operator.computational import ComputationalOperator
from neuralqx.operator.discrete import DiscreteOperator
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from ._utils import result_dtype
from .base import WrappedOperator
from .cost import PenaltyCost
from .squared import Squared
from .sum_of_squares import SumOfSquares


class _RowAdapter(ComputationalOperator):
    """Allow a public-only DiscreteOperator to participate in matrix products."""

    rows: DiscreteOperator

    @property
    def dtype(self):
        return self.rows.dtype

    @property
    def max_conn_size(self):
        return self.rows.max_conn_size

    @property
    def is_hermitian(self):
        return self.rows.is_hermitian

    @property
    def is_diagonal(self):
        return self.rows.is_diagonal

    @property
    def adjoint(self):
        return _linear(self.rows.adjoint)

    def _get_conn_padded_kernel(self, state):
        x, m = self.rows.get_conn_padded(state[None, :])
        return x[0], m[0]

    def _get_conn_padded_batch_kernel(self, states):
        return self.rows.get_conn_padded(states)


def _linear(op):
    if isinstance(op, ComputationalOperator):
        return op
    if isinstance(op, DiscreteOperator):
        return _RowAdapter(op.hilbert, op)
    if isinstance(op, Squared):
        a = _linear(op.operator)
        return (a if a.is_hermitian else a.adjoint) @ a
    if isinstance(op, SumOfSquares):
        return sum(_linear(term) for term in op)
    raise NeuralqxTypeError("A connected moment needs a discrete linear action.")


def _moment_actions(operator):
    """Expand matrix products once per immutable measurement."""
    single = operator.other is None
    same = single or operator.operator is operator.other
    a = _linear(operator.operator)
    b = a if same else _linear(operator.other)
    diagonal = a.is_diagonal and b.is_diagonal
    factorized = operator.assume_full_support and not diagonal
    actions = [a] if same else [a, b]
    if not (diagonal or factorized):
        if single:
            actions.append((a if a.is_hermitian else a.adjoint) @ a)
        else:
            actions.append(a @ b)
            # For Hermitian parents <BA> = conj(<AB>), even at a node.
            if operator.symmetrized and not (same or operator.is_hermitian):
                actions.append(b @ a)
    return tuple(actions)


class QuantumFluctuation(WrappedOperator):
    r"""A quantum variance or a connected two-point function.

    With one argument the measured quantity is
    $\langle A^\dagger A\rangle-|\langle A\rangle|^2$, including for a
    non-Hermitian action. With two arguments it is
    $\langle AB\rangle-\langle A\rangle\langle B\rangle$. The product is
    ordered and the result can be complex. Setting `symmetrized=True` replaces
    $AB$ by $(AB+BA)/2$.

    This is a nonlinear function of expectations. Use `state.expect` or
    `state.expect_and_grad` and pass weighted terms to a driver as a tuple.
    There is no state-independent matrix for a connected moment.

    Attributes:
        operator: First linear action on the sampled Hilbert space.
        other: Optional second action on that same space.
        symmetrized: Average the two product orderings for a pair.
        assume_full_support: Use the one-action norm for a variance or the
            inner product of actions for a Hermitian pair. Only enable this
            when the sampling distribution covers the action outputs,
            including throughout optimisation. The default retains paths
            through zero-amplitude configurations.
    """

    other: AbstractOperator | None = None
    symmetrized: bool = field(static=True, default=False, kw_only=True)
    assume_full_support: bool = field(static=True, default=False, kw_only=True)

    def __post_init__(self):
        super().__post_init__()
        for flag in (self.symmetrized, self.assume_full_support):
            if type(flag) is not bool:
                raise NeuralqxTypeError("Fluctuation options must be static booleans.")
        for action in (self.operator, self.other):
            if action is None:
                continue
            if not isinstance(action, (DiscreteOperator, Squared, SumOfSquares)):
                raise NeuralqxTypeError("QuantumFluctuation requires linear discrete actions.")
            if action.hilbert is not self.hilbert and action.hilbert != self.hilbert:
                raise NeuralqxValueError("Both actions must use the same Hilbert space.")
        if self.symmetrized and self.other is None:
            raise NeuralqxValueError("symmetrized=True requires two actions.")
        if (
            self.assume_full_support
            and self.other is not None
            and not (self.operator.is_hermitian and self.other.is_hermitian)
        ):
            raise NeuralqxValueError("A factorized pair requires two Hermitian actions.")

    @cached_property
    def _moment_actions(self):
        # Cache the immutable actions only. Connections, amplitudes and
        # normalizers depend on the batch and must never be reused here.
        # A first evaluation inside an outer jit must not cache tracers
        # for scalar coefficients constructed from Python constants.
        with jax.ensure_compile_time_eval():
            return _moment_actions(self)

    @property
    def dtype(self):
        """Common matrix-element dtype of the underlying actions."""
        return result_dtype(self.operator, self.other if self.other is not None else self.operator)

    @property
    def is_hermitian(self):
        """Whether the connected moment is known to be real."""
        if self.other is None:
            return True
        return bool(
            self.operator.is_hermitian
            and self.other.is_hermitian
            # A pytree round trip can break object aliases. Only explicit
            # symmetrization or known commutation guarantees a real pair.
            and (self.symmetrized or (self.operator.is_diagonal and self.other.is_diagonal))
        )

    @property
    def adjoint(self):
        """Conjugate the correlation by reversing and adjoining both actions."""
        if self.is_hermitian:
            return self
        return self.replace(operator=self.other.adjoint, other=self.operator.adjoint)

    def __mul__(self, coefficient):
        """Scale this term in a loss without scaling either parent action."""
        if is_scalar_like(coefficient):
            return PenaltyCost(self, coefficient)
        return NotImplemented

    __rmul__ = __mul__
