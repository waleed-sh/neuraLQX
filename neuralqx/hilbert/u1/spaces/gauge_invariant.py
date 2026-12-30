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


"""gauge invariant homogeneous U(1)^N Hilbert space.

This module defines the constructive gauge-fixed U(1) Hilbert space. Gauge
relations identify slave edges whose values are recomputed from free edges,
allowing random sampling and proposal updates to stay on the gauge-fixing slice.
"""

from __future__ import annotations

from math import prod
from typing import Any

import jax.numpy as jnp
import numpy as np

import jax

from neuralqx.hilbert.index._labels import checked_labels
from neuralqx.hilbert.index._labels import integer_label
from neuralqx.hilbert.index.discrete import _basis
from neuralqx.hilbert.index.discrete import _invalid_states
from neuralqx.hilbert.index.discrete import _rank_row
from neuralqx.hilbert.index.discrete import _unrank_number
from neuralqx.hilbert.u1.constraints import GaugeFixingSpec
from neuralqx.hilbert.u1.constraints import GaugeFixingTopology
from neuralqx.hilbert.u1.constraints import GaugeRelation
from neuralqx.hilbert.u1.constraints import build_topology
from neuralqx.hilbert.u1.constraints import pretty_gauge_fixing
from neuralqx.hilbert.u1.random import reimpose_gauge_fixing_jit
from neuralqx.hilbert.u1.utils.gauge_setup import constrained_dimension
from neuralqx.hilbert.u1.utils.gauge_setup import constraint_from_topology
from neuralqx.hilbert.u1.utils.gauge_setup import relations_from_inputs
from neuralqx.hilbert.u1.utils.gauge_setup import validate_integer_constraint_range
from neuralqx.hilbert.u1.utils import freeze_gauge_fixing
from neuralqx.hilbert.u1.utils import scientific_int
from neuralqx.hilbert.utils import INDEX_LIMIT
from neuralqx.hilbert.utils import ensure_2d_trailing
from neuralqx.hilbert.utils import restore_trailing
from neuralqx.hilbert.utils._validation import check_success
from neuralqx.utils.errors import NeuralqxRuntimeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from .unconstrained import U1Hilbert


class U1GaugeInvariantHilbert(U1Hilbert):
    """Constructive gauge-fixed homogeneous U(1)^N edge Hilbert space.

    ``U1GaugeInvariantHilbert`` represents the physical subspace obtained by
    reconstructing selected slave edges from independently sampled free edges.
    Each relation expresses one base edge as a signed modular sum of other base
    edges, and the same relation is applied independently to every U(1) gauge
    component. The resulting flat state layout is identical to
    :class:`U1Hilbert`, but not every locally valid charge assignment is
    accepted.

    Gauge fixing can be supplied explicitly through ``gauge_fixing`` or
    generated from the graph when ``auto_constraint`` is true. During
    construction the relations are frozen, topologically ordered, converted
    into a discrete constraint, and used to compute the exact constrained
    dimension. Sampling draws free-edge values and then reconstructs slave
    values, while proposal moves are projected back onto the gauge-fixing slice
    after updates.

    Basis labels count only independent charges. Their order follows gauge
    component and then increasing free edge index, with the last digit varying
    fastest. Decoding returns the full edge layout used by operators and
    samplers. A saved state vector therefore depends on the resolved choice
    of free edges.

    Args:
        gauge_fixing: Optional user-facing gauge-fixing specification.
        auto_constraint: Whether to generate spanning-tree gauge fixing
            automatically from the graph.

    Attributes:
        gauge_fixing: Frozen user-facing gauge-fixing specification.
        auto_constraint: Whether spanning-tree gauge fixing is generated.
        relations: Resolved constructive gauge relations.
        topology: Dependency topology for free and slave edges.
    """

    gauge_fixing: GaugeFixingSpec | None = field(static=True, default=None)
    """Frozen user-facing gauge-fixing specification."""
    auto_constraint: bool = field(static=True, default=False)
    """Whether spanning-tree gauge fixing is generated."""
    relations: tuple[GaugeRelation, ...] = field(
        static=True,
        init=False,
        default_factory=tuple,
        repr=False,
    )
    """Resolved constructive gauge relations."""
    topology: GaugeFixingTopology = field(static=True, init=False, default=None)
    """Dependency topology for free and slave edges."""

    def __post_init__(self) -> None:
        """Resolves gauge fixing and rebuilds constrained metadata."""
        validate_integer_constraint_range(self.cutoff, self.step)
        object.__setattr__(self, "gauge_fixing", freeze_gauge_fixing(self.gauge_fixing))
        super().__post_init__()
        relations = relations_from_inputs(self)
        topology = build_topology(relations, n_edges=self.tiny_size)
        constraint = constraint_from_topology(self, relations, topology)
        dimension = constrained_dimension(self, topology)

        object.__setattr__(self, "relations", relations)
        object.__setattr__(self, "topology", topology)
        object.__setattr__(self, "constraint", constraint)
        object.__setattr__(self, "_dimension", dimension)
        object.__setattr__(self, "_dimension_pretty", scientific_int(dimension))
        constraint.validate_hilbert(self)

    def __hash__(self) -> int:
        """Returns a structural hash for the gauge invariant space."""
        return hash(
            (
                type(self),
                self.graph,
                self.cutoff,
                self.step,
                self.gauge_dimensions,
                self.positive_qn,
                self.qn_start,
                self.relations,
            )
        )

    @property
    def constraints_base(self) -> tuple[GaugeRelation, ...]:
        """Resolved constructive gauge relations."""
        return self.relations

    @property
    def gauge_fixing_topology(self) -> GaugeFixingTopology:
        """Dependency topology for free and slave edges."""
        return self.topology

    @property
    def _free_base_edges(self) -> tuple[int, ...]:
        """Base graph edges that remain independent after gauge fixing."""
        return self.topology.free

    @property
    def is_indexable(self) -> bool:
        """Whether the physical basis fits the JAX int32 indexing limit."""
        return self.dimension <= INDEX_LIMIT and self._charges_fit()

    def _charges_fit(self) -> bool:
        """Check that local digits and charges can be represented on device."""
        if self.local_size > INDEX_LIMIT:
            return False
        if np.issubdtype(self.dtype, np.integer):
            limits = np.iinfo(self.dtype)
            return all(
                limits.min <= value <= limits.max
                for value in (self.q_min, self.q_max, self.q_step)
            )
        return True

    @property
    def _free_sites(self) -> tuple[int, ...]:
        """Independent scalar sites in the existing component-major layout."""
        return tuple(
            component * self.tiny_size + edge
            for component in range(self.gauge_dimensions)
            for edge in self.topology.free
        )

    def _check_indexable(self, *, python: bool = False) -> None:
        if not self._charges_fit():
            raise NeuralqxRuntimeError(
                "The local U(1) charge range exceeds the device charge or int32 digit range."
            )
        if not python and self.dimension > INDEX_LIMIT:
            raise NeuralqxRuntimeError(
                "The physical U(1) basis is too large for JAX int32 indexing. "
                "Use states_to_numbers_python or numbers_to_states_python."
            )

    def _free_digits(self, states: Any, validate: bool) -> jax.Array:
        # JAX can narrow host int64 inputs before membership checks when
        # x64 is disabled. A multiple of 2**32 must not alias a valid charge.
        if (
            validate
            and isinstance(states, np.ndarray)
            and states.dtype.kind in "iu"
            and states.dtype.itemsize > 4
            and states.size
            and (
                int(states.min()) < min(self.q_min, self.q_max)
                or int(states.max()) > max(self.q_min, self.q_max)
            )
        ):
            _invalid_states()
        arr = jnp.asarray(states)
        if arr.shape[-1:] != (self.size,):
            raise NeuralqxValueError(
                f"Expected a trailing dimension of {self.size}, got shape {arr.shape}."
            )
        if validate:
            # Check every charge before discarding the dependent coordinates.
            valid = self.local_states_valid(arr) & self.check_states(
                arr.astype(self.dtype)
            )
            check_success(jnp.all(valid), _invalid_states)
        free = jnp.take(arr, jnp.asarray(self._free_sites, jnp.int32), axis=-1)
        return self.local_space.values_to_indices(free)

    def _from_free_digits(self, digits: jax.Array) -> jax.Array:
        free = self.local_space.indices_to_values(digits)
        states = jnp.zeros((*digits.shape[:-1], self.size), dtype=self.dtype)
        sites = jnp.asarray(self._free_sites, dtype=jnp.int32)
        states = states.at[..., sites].set(
            free, indices_are_sorted=True, unique_indices=True
        )
        # Flattening independently partitioned batch axes can force an all-gather.
        return reimpose_gauge_fixing_jit(self, states)

    def states_to_numbers(self, states: Any, *, validate: bool = False) -> jax.Array:
        """Rank physical U(1) configurations by their independent charges.

        For each gauge component, free edges appear in increasing edge index
        order. The last free charge of the last component varies fastest.
        No table of physical states is required.

        Args:
            states: Complete configurations with trailing dimension ``size``.
            validate: Check the local ranges and every gauge relation. Leave
                this static under JIT. With validation disabled the caller
                must supply physical states, as dependent charges are ignored.

        Returns:
            Int32 labels with the leading batch shape of ``states``.
        """
        self._check_indexable()
        digits = self._free_digits(states, validate)
        strides = _basis((self.local_size,) * digits.shape[-1])
        return digits @ jnp.asarray(strides, dtype=jnp.int32)

    def numbers_to_states(self, numbers: Any, *, validate: bool = True) -> jax.Array:
        """Decode physical labels and reconstruct the dependent charges.

        Args:
            numbers: Integer labels in ``[0, dimension)`` of any batch shape.
            validate: Check the label type and bounds before conversion.
                Use False only for trusted labels and keep this static under JIT.

        Returns:
            Charge configurations with shape ``(*numbers.shape, size)``.
            A tree with no free edges has a single label, zero.
        """
        self._check_indexable()
        labels = (
            checked_labels(numbers, self.dimension)
            if validate
            else jnp.asarray(numbers, dtype=jnp.int32)
        )
        strides = _basis(
            (self.local_size,) * (self.gauge_dimensions * self.topology.n_free)
        )
        digits = (
            labels[..., None] // jnp.asarray(strides, jnp.int32)
        ) % self.local_size
        return self._from_free_digits(digits)

    def states_to_numbers_python(self, states: Any, *, validate: bool = False) -> Any:
        """Rank configurations on the host with arbitrary-size Python integers.

        Args:
            states: Full configurations with trailing dimension ``size``.
            validate: Check both local charges and the gauge relations.

        Returns:
            A Python integer for a single state or a NumPy object array for
            a batch. This host method also works beyond the JAX label limit.
        """
        self._check_indexable(python=True)
        digits = np.asarray(jax.device_get(self._free_digits(states, validate)))
        shape = digits.shape[:-1]
        bases = (self.local_size,) * digits.shape[-1]
        rows = digits.reshape((prod(shape), len(bases)))
        ranks = [_rank_row(row, bases) for row in rows]
        return np.asarray(ranks, dtype=object).reshape(shape) if shape else ranks[0]

    def numbers_to_states_python(self, numbers: Any) -> jax.Array:
        """Decode arbitrary-size host integer labels in the physical basis.

        Args:
            numbers: An integer or array of integers in ``[0, dimension)``.

        Returns:
            A JAX array in the same full charge layout as ``numbers_to_states``.
            Only the requested rows are constructed.
        """
        self._check_indexable(python=True)
        labels = np.asarray(numbers, dtype=object)
        bases = (self.local_size,) * (self.gauge_dimensions * self.topology.n_free)
        rows = [_unrank_number(integer_label(n), bases) for n in labels.flat]
        digits = jnp.asarray(rows, dtype=jnp.int32).reshape((*labels.shape, len(bases)))
        return self._from_free_digits(digits)

    def all_states(self, *, max_states: int = 1_000_000) -> jax.Array:
        """Enumerate the physical U(1) basis in ascending label order.

        Args:
            max_states: Limit on the number of physical configurations.

        Returns:
            A ``(dimension, size)`` charge array built from the independent
            coordinates alone, without filtering the unconstrained product.

        Raises:
            RuntimeError: The physical dimension exceeds ``max_states`` or
                the JAX int32 indexing limit.
        """
        if self.dimension > max_states:
            raise NeuralqxRuntimeError(
                f"Refusing to materialize {self.dimension} physical states. "
                f"Increase max_states={max_states} explicitly to allow this."
            )
        self._check_indexable()
        return self.numbers_to_states(
            jnp.arange(self.dimension, dtype=jnp.int32), validate=False
        )

    def reimpose_gauge_fixing(self, states: Any) -> jax.Array:
        """Recomputes slave edges from free edges.

        Args:
            states: State array whose trailing dimension equals :attr:`size`.

        Returns:
            State array with gauge-fixing relations restored. Free edge values
            are preserved, and slave edge values are overwritten according to
            the dependency order stored in :attr:`topology`.
        """
        arr, single, batch = ensure_2d_trailing(states, self.size)
        out = reimpose_gauge_fixing_jit(self, arr)
        return restore_trailing(out, single, batch)

    def check_states(self, states: Any) -> jax.Array:
        """Checks whether U(1) states satisfy the resolved gauge fixing.

        Args:
            states: State array whose trailing dimension equals :attr:`size`.

        Returns:
            Boolean mask over the leading batch axes. A value is true only when
            all constructive relations hold in every gauge component.
        """
        return self.constraint(states)

    def is_gauge_invariant(self, states: Any) -> jax.Array:
        """Physics-language alias for :meth:`check_states`.

        Args:
            states: Candidate U(1) state array in the flat edge layout.

        Returns:
            Boolean mask indicating which states lie on the constructive
            gauge-fixing slice represented by this Hilbert space.
        """
        return self.check_states(states)

    def random_state(
        self,
        key: jax.Array,
        size: int | tuple[int, ...] | None = None,
        *,
        dtype: Any | None = None,
        max_trials: int = 1024,
    ) -> jax.Array:
        """Samples random gauge-fixed U(1) states.

        Args:
            key: JAX pseudo-random key.
            size: Optional leading batch shape.
            dtype: Optional dtype for state values.
            max_trials: Ignored because constructive projection is used.

        Returns:
            Random states with gauge fixing imposed.
        """
        del max_trials
        return self.reimpose_gauge_fixing(
            super().random_state(key, size=size, dtype=dtype)
        )

    def _project_after_update(self, states: jax.Array) -> jax.Array:
        """Projects proposal updates back onto the gauge-fixing slice."""
        return self.reimpose_gauge_fixing(states)

    def gauge_fixing_pretty(self) -> str:
        """Formats the resolved gauge-fixing relations for display.

        Returns:
            Multi-line text describing each slave edge and the signed source
            edges used to reconstruct it, using graph edge labels when the
            graph can provide them.
        """
        return pretty_gauge_fixing(self.graph, self.relations)

    def __repr__(self) -> str:
        """Returns a compact representation of constrained U(1) metadata.

        Returns:
            String containing the constrained dimension summary, local charge
            range parameters, graph edge count, gauge-component count, number
            of free base edges, number of gauge relations, and indexability
            status.
        """
        return (
            f"U1GaugeInvariantHilbert("
            f"dimensions={self.dimensions_pretty}, "
            f"cutoff={self.cutoff}, "
            f"step={self.step}, "
            f"local_size={self.local_size}, "
            f"n_edges={self.tiny_size}, "
            f"gauge_dimensions={self.gauge_dimensions}, "
            f"n_free={self.topology.n_free}, "
            f"n_relations={len(self.relations)}, "
            f"indexable={self.is_indexable})"
        )


ConstrainedU1Hilbert = U1GaugeInvariantHilbert
