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


"""Matrix-product wrapper for computational operators."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.hilbert import DiscreteHilbertSpace
from neuralqx.operator._algebra import is_known_real_scalar
from neuralqx.operator.computational import ComputationalOperator
from neuralqx.utils.struct import field

from ._compose import apply_product_batch
from ._compose import product_max_conn_size
from ._utils import as_operator_tuple
from ._utils import canonical_scalar
from ._utils import result_dtype
from ._utils import validate_operator_tuple


def _product_hilbert(wrapper: ProductOperator) -> DiscreteHilbertSpace:
    """Use the common Hilbert space of the product factors."""
    validate_operator_tuple(wrapper.operators)
    return wrapper.operators[0].hilbert


class ProductOperator(ComputationalOperator):
    r"""A lazy matrix product $c A_0 A_1\cdots A_{n-1}$.

    Factors are supplied in their mathematical order and must share a Hilbert
    space. With the row convention, a product row follows $A_0$ first, then
    $A_1$, and so on. This evaluates
    $(AB)_{q,q'}=\sum_r A_{q,r}B_{r,q'}$. The familiar ket action applies the
    rightmost factor first, but that is not the traversal used to build a row.

    The padded capacity is the product of the factors' capacities, which can
    grow quickly. The adjoint reverses the factor order, adjoints each factor,
    and conjugates the coefficient. General products are not declared
    Hermitian automatically, even if their factors are Hermitian.

    Attributes:
        operators (tuple[ComputationalOperator, ...] | Iterable[ComputationalOperator]): Nonempty sequence of computational operators in the stated algebraic order.
        coefficient (Any): Scalar multiplying the complete operator expression.
    """

    hilbert: DiscreteHilbertSpace = field(
        static=True,
        init=False,
        derived=_product_hilbert,
    )
    """Hilbert space defining the operator basis."""

    operators: tuple[ComputationalOperator, ...] | Iterable[ComputationalOperator] = (
        field(
            converter=as_operator_tuple,
        )
    )
    """Nonempty sequence of computational operators in the stated algebraic order."""

    coefficient: Any = field(default=1.0)
    """Scalar multiplying the complete operator expression."""

    def __post_init__(self) -> None:
        """Validate the construction arguments and prepare static kernel metadata."""
        object.__setattr__(self, "coefficient", canonical_scalar(self.coefficient))
        super().__post_init__()

    def residual_output_support(self):
        """Follow the factors from the rightmost input to the leftmost output. Local stencils can
        be combined into one set of changed sites. If any factor has unknown support, the
        product uses the general fallback.
        """
        from ..residual_proposal import ProductSupport
        from ..residual_proposal import SiteSupport
        from ..residual_proposal import composable

        terms = tuple(composable(t) for t in reversed(self.operators))
        if any(t is None for t in terms):
            return None
        if all(isinstance(t, SiteSupport) for t in terms):
            # Replacing any subset of the union covers each multi-step path.
            sites = tuple(sorted({s for t in terms for g in t.sites for s in g}))
            return SiteSupport(self.hilbert, (sites,))
        return ProductSupport(terms)

    @property
    def max_conn_size(self) -> int:
        """Maximum number of padded connections emitted for one input configuration."""
        return product_max_conn_size(self.operators)

    @property
    def dtype(self) -> jnp.dtype:
        """Real or complex dtype used for the matrix elements."""
        return result_dtype(*self.operators, self.coefficient)

    @property
    def is_hermitian(self) -> bool:
        """Whether this operator is known to equal its conjugate transpose."""
        if len(self.operators) == 1:
            return bool(
                self.operators[0].is_hermitian
                and is_known_real_scalar(self.coefficient)
            )
        return False

    @property
    def is_diagonal(self) -> bool:
        """Whether every nonzero matrix element connects a configuration to itself."""
        return all(
            bool(getattr(operator, "is_diagonal", False)) for operator in self.operators
        )

    @property
    def adjoint(self) -> ProductOperator:
        r"""Return the conjugate transpose, with entries $A^\dagger_{q,q'}=A^*_{q',q}$."""
        return ProductOperator(
            tuple(operator.adjoint for operator in reversed(self.operators)),
            coefficient=jnp.conj(self.coefficient),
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
        return apply_product_batch(
            self.operators,
            states_2d,
            coefficient=self.coefficient,
            dtype=self.dtype,
        )


__all__ = ["ProductOperator"]
