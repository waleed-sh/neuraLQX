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

"""Discrete operator base functionality."""

from __future__ import annotations

import abc
from typing import Any

import jax.numpy as jnp
from jax.experimental.sparse import BCOO

import jax
from neuralqx.hilbert import DiscreteHilbertSpace
from neuralqx.hilbert import U1GaugeInvariantHilbert
from neuralqx.utils.errors import NeuralqxRuntimeError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError

from ._batching import flatten_states
from .abstract import AbstractOperator


class DiscreteOperator(AbstractOperator):
    r"""An operator specified by its rows in a discrete basis.

    For an input configuration $q$, connected configurations $q'$ carry matrix
    elements $A_{q,q'}=\langle q|A|q'\rangle$. This is the convention used by
    local estimators and by `to_sparse` and `to_dense`. A kernel may emit the
    same target more than once. Such contributions add, including cancellations.

    Padded methods preserve a fixed connection axis for JAX compilation.
    `get_conn` removes padding for inspection outside JIT. Matrix conversion
    requires an indexable Hilbert space and enumerates its complete basis.

    Attributes:
        hilbert (DiscreteHilbertSpace): Discrete Hilbert space defining the basis and its ordering.
    """

    hilbert: DiscreteHilbertSpace
    """Hilbert space defining the operator basis."""

    def __post_init__(self) -> None:
        """Validate the construction arguments and prepare static kernel metadata."""
        if not isinstance(self.hilbert, DiscreteHilbertSpace):
            raise NeuralqxTypeError(
                "Discrete operators must act on a DiscreteHilbertSpace, "
                f"got {type(self.hilbert).__name__}."
            )

    @property
    @abc.abstractmethod
    def max_conn_size(self) -> int:
        """Maximum padded number of connected states per input state."""

    @property
    def is_diagonal(self) -> bool:
        """Whether this operator only connects a basis state to itself."""
        return False

    @abc.abstractmethod
    def get_conn_padded(
        self, states: Any, **kwargs: Any
    ) -> tuple[jax.Array, jax.Array]:
        """Return padded connected states and matrix elements."""

    def residual_output_support(self):
        """Describe the columns of this action for a FullResidual measurement.

        The default returns a one-label cover for diagonal operators and `None`
        otherwise. Return `SiteSupport` or a custom `OutputSupport` if the
        possible changes from an input ket are known. Additional candidate
        outputs are allowed. Omitting a nonzero entry biases the residual.
        Return `ReciprocalSupport()` only when numerical forward and adjoint
        connectivity agree after coalescing. A physical Hermiticity flag alone
        does not establish that property for two independent kernels.
        """
        if self.is_diagonal:
            from .residual_proposal import DiagonalSupport

            return DiagonalSupport()
        return None

    def get_conn_coalesced(
        self, states: Any, **kwargs: Any
    ) -> tuple[jax.Array, jax.Array]:
        """Return unique nonzero targets followed by zero padding, JIT-compatible.

        Duplicate amplitudes are summed before testing for exact cancellation.
        The padded capacity stays ``max_conn_size``. Use ``get_conn`` to obtain
        a variable-length row outside JIT.
        """
        from .connectivity import coalesce_connections

        xp, mels = coalesce_connections(*self.get_conn_padded(states, **kwargs))
        source = jnp.asarray(states)[..., None, :]
        return jnp.where((mels != 0)[..., None], xp, source), mels

    def get_conn_flattened(
        self,
        states: Any,
        sections: Any | None = None,
        *,
        pad: bool = False,
        **kwargs: Any,
    ) -> tuple[jax.Array, jax.Array]:
        """Concatenate the connected rows of a batch.

        Args:
            states: Configurations with final axis `hilbert.size`.
            sections: Optional writable host array filled with cumulative row
                lengths. Its length must equal the flattened batch size.
            pad: Retain all padded branches when true. Otherwise coalesce
                duplicate targets and remove zero amplitudes.
            **kwargs: Execution options forwarded to `get_conn_padded`.

        Returns:
            result (tuple[jax.Array, jax.Array]): A rank-two target array and a rank-one amplitude array. Removing
                zeros produces a data-dependent shape and must be done outside JIT.
        """
        flat, _single, _batch_shape = flatten_states(states, self.hilbert.size)
        x_primes, mels = (
            self.get_conn_padded(flat, **kwargs)
            if pad
            else self.get_conn_coalesced(flat, **kwargs)
        )
        xp_flat = x_primes.reshape((-1, self.hilbert.size))
        mel_flat = mels.reshape((-1,))

        if pad:
            counts = jnp.full((flat.shape[0],), int(mels.shape[-1]), dtype=jnp.int32)
        else:
            mask = mel_flat != 0
            xp_flat = xp_flat[mask]
            mel_flat = mel_flat[mask]
            counts = jnp.sum(mels != 0, axis=-1).astype(jnp.int32)

        cumulative = jnp.cumsum(counts)
        if sections is not None:
            sections[...] = jax.device_get(cumulative)
        return xp_flat, mel_flat

    def get_conn(self, state: Any, **kwargs: Any) -> tuple[jax.Array, jax.Array]:
        """Return nonzero connected states for one input state."""
        flat, single, _batch_shape = flatten_states(state, self.hilbert.size)
        if not single:
            raise NeuralqxValueError(
                "get_conn expects one state. Use get_conn_padded for batches."
            )
        x_primes, mels = self.get_conn_coalesced(flat, **kwargs)
        x_primes = x_primes[0]
        mels = mels[0]
        mask = mels != 0
        return x_primes[mask], mels[mask]

    def n_conn(self, states: Any, **kwargs: Any) -> jax.Array:
        """Return the number of distinct nonzero targets per input state."""
        _x_primes, mels = self.get_conn_coalesced(states, **kwargs)
        return jnp.sum(mels != 0, axis=-1).astype(jnp.int32)

    def to_sparse(self, *, max_states: int = 1_000_000) -> BCOO:
        """Return a sparse matrix representation for small indexable spaces.

        Rows are the input basis states and columns are the connected states
        returned by :meth:`get_conn_padded`, matching the local-estimator
        convention used throughout neuraLQX. In a constructive U(1) basis,
        every nonzero connection must satisfy the gauge relations. Unused
        padding slots may contain arbitrary targets.
        """
        if not self.hilbert.is_indexable:
            raise NeuralqxRuntimeError("to_sparse requires an indexable Hilbert space.")

        states = self.hilbert.all_states(max_states=max_states)
        x_primes, mels = self.get_conn_padded(states, use_streaming=False)
        if isinstance(self.hilbert, U1GaugeInvariantHilbert):
            # Ranking reads only free charges. An unphysical target could
            # otherwise alias a physical column with the same free charges.
            x_primes = jnp.where((mels != 0)[..., None], x_primes, states[:, None, :])
            if not bool(jnp.all(self.hilbert.is_valid(x_primes))):
                raise NeuralqxValueError(
                    "A nonzero matrix element connects outside the physical U(1) Hilbert space."
                )
        n_states = int(states.shape[0])
        cols = self.hilbert.states_to_numbers(x_primes).reshape((-1,))
        rows = jnp.repeat(jnp.arange(n_states, dtype=cols.dtype), int(mels.shape[-1]))
        data = mels.reshape((-1,))
        mask = data != 0
        indices = jnp.stack((rows[mask], cols[mask]), axis=-1)
        return BCOO((data[mask], indices), shape=(n_states, n_states)).sum_duplicates()

    def to_dense(self, *, max_states: int = 1_000_000) -> jax.Array:
        """Materialize the complete matrix in the Hilbert space's basis ordering.

        Args:
            max_states: Upper bound passed to basis enumeration.

        Returns:
            result (jax.Array): A square JAX array with one row and column per basis state. Storage
                grows quadratically with the Hilbert space dimension.
        """
        return self.to_sparse(max_states=max_states).todense()


__all__ = ["DiscreteOperator"]
