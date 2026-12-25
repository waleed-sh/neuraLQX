# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Linear-combination wrapper for computational operators."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.hilbert import DiscreteHilbertSpace
from neuralqx.operator._algebra import is_known_real_scalar
from neuralqx.operator.computational import ComputationalOperator
from neuralqx.utils.struct import field

from ._utils import as_operator_tuple
from ._utils import canonical_coefficients
from ._utils import result_dtype
from ._utils import validate_operator_tuple


def _sum_hilbert(wrapper: SumOperator) -> DiscreteHilbertSpace:
    """Use the common Hilbert space of the sum terms."""
    validate_operator_tuple(wrapper.operators)
    return wrapper.operators[0].hilbert


class SumOperator(ComputationalOperator):
    r"""A lazy linear combination $\sum_i c_i A_i$ of computational operators.

    All terms must act on the same Hilbert space. A scalar coefficient is
    broadcast to every term, or one coefficient may be supplied per operator.
    Padded output concatenates the terms' rows. Repeated targets and exact
    cancellations are resolved by the coalesced connectivity interface.

    The connection capacity is the sum of the individual capacities. No full
    matrix is constructed.

    Attributes:
        operators (tuple[ComputationalOperator, ...] | Iterable[ComputationalOperator]): Nonempty sequence of computational operators in the stated algebraic order.
        coefficients (Any): Scalar broadcast to all terms, or one coefficient per term.
    """

    hilbert: DiscreteHilbertSpace = field(
        static=True,
        init=False,
        derived=_sum_hilbert,
    )
    """Hilbert space defining the operator basis."""

    operators: tuple[ComputationalOperator, ...] | Iterable[ComputationalOperator] = (
        field(
            converter=as_operator_tuple,
        )
    )
    """Nonempty sequence of computational operators in the stated algebraic order."""

    coefficients: Any = field(default=1.0)
    """Scalar broadcast to all terms, or one coefficient per term."""

    def __post_init__(self) -> None:
        """Validate the construction arguments and prepare static kernel metadata."""
        object.__setattr__(
            self,
            "coefficients",
            canonical_coefficients(self.coefficients, len(self.operators)),
        )
        super().__post_init__()

    def residual_output_support(self):
        """Combine the possible changes of all terms. A destination reached by several terms is
        sampled with its full proposal probability. Physical coefficients are summed in the
        action row.
        """
        from ..residual_proposal import SiteSupport
        from ..residual_proposal import UnionSupport
        from ..residual_proposal import composable

        terms = tuple(composable(t) for t in self.operators)
        if any(t is None for t in terms):
            return None
        if all(isinstance(t, SiteSupport) for t in terms):
            return SiteSupport(self.hilbert, tuple(g for t in terms for g in t.sites))
        return UnionSupport(terms)

    @property
    def max_conn_size(self) -> int:
        """Maximum number of padded connections emitted for one input configuration."""
        return int(sum(int(operator.max_conn_size) for operator in self.operators))

    @property
    def dtype(self) -> jnp.dtype:
        """Real or complex dtype used for the matrix elements."""
        return result_dtype(*self.operators, self.coefficients)

    @property
    def is_hermitian(self) -> bool:
        """Whether this operator is known to equal its conjugate transpose."""
        if not all(operator.is_hermitian for operator in self.operators):
            return False
        if (
            not isinstance(self.coefficients, jax.core.Tracer)
            and self.coefficients.dtype.kind in "biuf"
        ):
            return True
        return all(is_known_real_scalar(c) for c in self.coefficients)

    @property
    def is_diagonal(self) -> bool:
        """Whether every nonzero matrix element connects a configuration to itself."""
        return all(
            bool(getattr(operator, "is_diagonal", False)) for operator in self.operators
        )

    @property
    def adjoint(self) -> SumOperator:
        r"""Return the conjugate transpose, with entries $A^\dagger_{q,q'}=A^*_{q',q}$."""
        return SumOperator(
            tuple(operator.adjoint for operator in self.operators),
            coefficients=jnp.conj(self.coefficients),
        )

    def _get_conn_padded_kernel(self, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the connected row for one configuration.

        Args:
            state: Flat configuration with shape `(hilbert.size,)`.

        Returns:
            result (tuple[jax.Array, jax.Array]): Targets of shape `(max_conn_size, hilbert.size)` and their row matrix
                elements of shape `(max_conn_size,)`. Zero amplitudes mark padding.
        """
        x_primes, mels = self._get_conn_padded_batch_kernel(state[None, :])
        return x_primes[0], mels[0]

    def _get_conn_padded_batch_kernel(
        self,
        states_2d: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        """Evaluate padded rows for a rank-two batch of configurations.

        Args:
            states_2d: Input configurations with shape `(batch, hilbert.size)`.

        Returns:
            result (tuple[jax.Array, jax.Array]): Targets and amplitudes with a leading batch axis. Duplicate targets
                retain separate contributions until connectivity is coalesced.
        """
        x_parts = []
        mel_parts = []
        coefficients = self.coefficients.astype(self.dtype)
        for idx, operator in enumerate(self.operators):
            x_primes, mels = operator._get_conn_padded_batch_kernel(states_2d)
            x_parts.append(x_primes)
            mel_parts.append(mels.astype(self.dtype) * coefficients[idx])
        return jnp.concatenate(x_parts, axis=1), jnp.concatenate(mel_parts, axis=1)


__all__ = ["SumOperator"]
