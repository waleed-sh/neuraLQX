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

"""Scalar multiplication wrapper for computational operators."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.operator._algebra import is_known_real_scalar
from neuralqx.utils.struct import field

from ._utils import canonical_scalar
from ._utils import result_dtype
from .base import ComputationalWrappedOperator


class ScaledOperator(ComputationalWrappedOperator):
    r"""A scalar multiple $cA$ of a computational operator.

    Connectivity is inherited from $A$ and every amplitude is multiplied by
    $c$. The result dtype includes both the operator and the scalar. Complex
    coefficients are supported, and the adjoint is $c^*A^\dagger$. A real
    coefficient preserves a known Hermiticity declaration.

    Attributes:
        operator (AbstractOperator): Parent operator from which this wrapper is constructed.
        coefficient (Any): Scalar multiplying the complete operator expression.
    """

    coefficient: Any = field(default=1.0)
    """Scalar multiplying the complete operator expression."""

    def __post_init__(self) -> None:
        """Validate the construction arguments and prepare static kernel metadata."""
        super().__post_init__()
        object.__setattr__(self, "coefficient", canonical_scalar(self.coefficient))

    def residual_output_support(self):
        """Use the underlying action to cover all destinations. The scalar enters the physical
        matrix element and can turn any proposed contribution into zero.
        """
        from ..residual_proposal import composable

        return composable(self.operator)

    @property
    def max_conn_size(self) -> int:
        """Maximum number of padded connections emitted for one input configuration."""
        return int(self.operator.max_conn_size)

    @property
    def dtype(self) -> jnp.dtype:
        """Real or complex dtype used for the matrix elements."""
        return result_dtype(self.operator, self.coefficient)

    @property
    def is_hermitian(self) -> bool:
        """Whether this operator is known to equal its conjugate transpose."""
        return bool(
            self.operator.is_hermitian and is_known_real_scalar(self.coefficient)
        )

    @property
    def is_diagonal(self) -> bool:
        """Whether every nonzero matrix element connects a configuration to itself."""
        return bool(getattr(self.operator, "is_diagonal", False))

    @property
    def adjoint(self) -> ScaledOperator:
        r"""Return the conjugate transpose, with entries $A^\dagger_{q,q'}=A^*_{q',q}$."""
        return ScaledOperator(self.operator.adjoint, jnp.conj(self.coefficient))

    def _get_conn_padded_kernel(self, state: jax.Array) -> tuple[jax.Array, jax.Array]:
        """Return the connected row for one configuration.

        Args:
            state: Flat configuration with shape `(hilbert.size,)`.

        Returns:
            result (tuple[jax.Array, jax.Array]): Targets of shape `(max_conn_size, hilbert.size)` and their row matrix
                elements of shape `(max_conn_size,)`. Zero amplitudes mark padding.
        """
        x_primes, mels = self.operator._get_conn_padded_kernel(state)
        return x_primes, jnp.asarray(self.coefficient, dtype=self.dtype) * mels.astype(
            self.dtype
        )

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
        x_primes, mels = self.operator._get_conn_padded_batch_kernel(states_2d)
        return x_primes, jnp.asarray(self.coefficient, dtype=self.dtype) * mels.astype(
            self.dtype
        )


__all__ = ["ScaledOperator"]
