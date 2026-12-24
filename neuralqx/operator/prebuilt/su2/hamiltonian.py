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


"""Minimal-loop, graph-preserving Euclidean Thiemann vertex constraint."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from ._holonomy.cycles import minimal_vertex_loops
from ._holonomy.table_kernel import compile_loop
from ._holonomy.table_packing import compact_table_connections
from ._holonomy.table_packing import compact_table_kernels
from ._runtime_holonomy.compiler import compile_sector_loop
from ._runtime_holonomy.factors import cached_vertex_factors
from ._runtime_holonomy.inputs import state_path
from ._runtime_holonomy.packing import _cached_compact_connections
from ._runtime_holonomy.packing import _pack_loop_connections
from ._runtime_holonomy.packing import _scaled_pack as _scaled_pack
from ._runtime_holonomy.packing import _use_fused_preparation
from ._runtime_holonomy.volume import adjoint_columns
from ._runtime_holonomy.volume import cached_adjoint_columns
from ._tables import CompilationBudget
from ._tables import SU2Operator
from ._tables import prefer_sector_backend
from ._tables import real_positive
from ._tables import vertex_data
from ._volume_compile import VolumeEvaluation


class EuclideanVertexConstraint(SU2Operator):
    r"""Graph-preserving Euclidean Thiemann constraint at one vertex.

    For each incident edge pair $i<j$, the regulator averages uniformly over
    all shortest loops $\alpha$ through that pair. Each remaining leg $k$
    contributes its orientation sign times the fundamental trace
    $\mathrm{tr}[(h_\alpha-h_\alpha^{-1})h_k[h_k^{-1},V_v]]$.
    The sum is multiplied by the lapse and prefactor. By default it is
    divided by the number of noncoplanar unordered triples at the vertex.
    A vertex with no such triples has zero action.

    The cutoff projects the external spin networks. Inside the commutator a
    segment may reach $j_{\max}+1/2$, and the volume acts on a covariant
    total-spin-$1/2$ sector before the spinor indices are contracted. The
    adjoint conjugates and transposes the complete matrix elements.

    Attributes:
        hilbert (SU2GaugeInvariantHilbert): Gauge invariant SU(2) Hilbert space
            on the regulator graph.
        vertex (Any): Graph vertex identifier or zero-based layout position.
        prefactor (complex): Finite overall coupling. The default `1j` includes the
            commutator's imaginary prefactor in dimensionless units.
        lapse (float): Finite lapse at this vertex. Defaults to `1.0`.
        volume_scale (float): Positive multiplier of the Ashtekar-Lewandowski
            volume. Defaults to `1.0`.
        normalize_triples (bool): Divide by the noncoplanar triple count
            when true. Defaults to `True`.
        adjoint_flag (bool): Construct the adjoint when true. Defaults to `False`.
        budget (CompilationBudget): Limits on regulator loops, local tensors and
            padded connections. Defaults to [`CompilationBudget()`][neuralqx.operator.prebuilt.su2.CompilationBudget].
        volume_method (str): `"spectral"` diagonalises local volume blocks and
            `"srq"` applies shifted resolvent quadrature. The default `"auto"`
            chooses by dimension.
        spectral_max_dimension (int): Largest dimension eligible for automatic
            diagonalisation. Defaults to `64`. Zero selects quadrature.
        srq_order (int): Quadrature half-width, giving `2 * srq_order + 1`
            shifts. Defaults to `96`.
        srq_step (float): Positive spacing of the nodes in log shift. Defaults to `0.75`.
        srq_solve_rtol (float): Relative residual tolerance for the shifted
            systems. Defaults to `1e-12`.
        srq_maxiter (int): Maximum conjugate gradient iterations. Defaults to `256`.
        backend (str): `"table"` precomputes local recoupling coefficients and
            `"sector"` evaluates the spin sectors encountered in the input.
            The default `"auto"` uses estimated table size and the budget.

    A failed shifted solve raises during table construction. In the sector
    backend a failed solve produces nonfinite amplitudes during row evaluation.
    """

    vertex: Any = field(static=True)
    prefactor: complex = field(static=True, default=1j)
    lapse: float = field(static=True, default=1.0)
    volume_scale: float = field(static=True, default=1.0)
    normalize_triples: bool = field(static=True, default=True)
    adjoint_flag: bool = field(static=True, default=False)
    budget: CompilationBudget = field(static=True, default=CompilationBudget())
    volume_method: str = field(static=True, default="auto")
    spectral_max_dimension: int = field(static=True, default=64)
    srq_order: int = field(static=True, default=96)
    srq_step: float = field(static=True, default=0.75)
    srq_solve_rtol: float = field(static=True, default=1e-12)
    srq_maxiter: int = field(static=True, default=256)
    backend: str = field(static=True, default="auto")
    _kernels: tuple = field(init=False, default=())
    _weights: tuple = field(static=True, init=False, default=())
    _coefficient: complex = field(static=True, init=False, default=1j)

    def __post_init__(self):
        volume = VolumeEvaluation(
            self.volume_method,
            self.srq_order,
            self.srq_step,
            self.srq_solve_rtol,
            self.srq_maxiter,
            self.spectral_max_dimension,
        )
        if self.backend not in ("auto", "sector", "table"):
            raise NeuralqxValueError("backend must be 'auto', 'sector', or 'table'.")
        vertex, _, _, triples = vertex_data(self.hilbert, self.vertex)
        sector_backend = self.backend == "sector" or (
            self.backend == "auto" and prefer_sector_backend(self.hilbert, self.budget)
        )
        real_positive(self.volume_scale, "volume_scale")
        if not np.isfinite(self.prefactor) or not np.isfinite(self.lapse):
            raise NeuralqxValueError("prefactor and lapse must be finite.")
        ntriples = sum(bool(t[3]) for t in triples)
        kernels, weights = [], []
        # A coplanar vertex has no oriented volume insertion. Its zero row
        # needs no regulator kernels, even when the graph contains loops.
        if ntriples:
            for edges, directions, vertices, weight in minimal_vertex_loops(
                self.hilbert, self.vertex, max_loops=self.budget.max_connections
            ):
                kernels.append(
                    (compile_sector_loop if sector_backend else compile_loop)(
                        self.hilbert,
                        edges,
                        directions,
                        vertices,
                        self.budget,
                        special_vertex=vertex,
                        adjoint=self.adjoint_flag,
                        volume=volume,
                    )
                )
                weights.append(weight)
        self.budget.check(
            "total vertex connections",
            sum(k.capacity for k in kernels),
            self.budget.max_connections,
        )
        coefficient = (
            self.prefactor
            * self.lapse
            * self.volume_scale
            / (max(ntriples, 1) if self.normalize_triples else 1)
        )
        object.__setattr__(self, "_kernels", tuple(kernels))
        object.__setattr__(self, "_weights", tuple(weights))
        object.__setattr__(
            self,
            "_coefficient",
            (
                complex(coefficient).conjugate()
                if self.adjoint_flag
                else complex(coefficient)
            ),
        )
        super().__post_init__()

    @property
    def dtype(self):
        """Complex 128-bit dtype including the constraint prefactor."""
        return jnp.complex128

    def residual_output_support(self):
        """Describe which outputs a residual estimator must consider for one ket.

        Sector kernels use admissible edge shifts and intertwiner channels,
        so the cover includes targets whose adjoint amplitude rounds to zero.
        For table kernels, transposed coefficients certify reciprocal support
        when each loop changes a distinct edge set.

        Returns:
            A structural cover, a reciprocal-support certificate, or a
            single-label cover for an empty regulator. A return value of
            `None` lets the estimator select its general proposal.
        """
        from ...residual_proposal import DiagonalSupport
        from ...residual_proposal import ReciprocalSupport
        from ._output_support import SectorOutputSupport

        if not self._kernels:
            return DiagonalSupport()
        if hasattr(self._kernels[0], "special"):
            return SectorOutputSupport.from_kernels(self._kernels)
        # Each minimal simple loop changes a different set of edge labels.
        # The table backend transposes the stored local factors.
        if len({frozenset(k.edges) for k in self._kernels}) == len(self._kernels):
            return ReciprocalSupport()
        return None

    @property
    def max_conn_size(self):
        """Sum of the compiled loop widths, with one slot for an empty regulator."""
        return max(1, sum(k.capacity for k in self._kernels))

    @property
    def is_hermitian(self):
        """Return false for the generally non-Hermitian volume commutator ordering."""
        return False

    @property
    def adjoint(self):
        """Return the opposite adjoint setting, including the conjugated prefactor."""
        return self.replace(adjoint_flag=not self.adjoint_flag)

    def _get_conn_padded_direct(self, states_2d):
        # Sector stages are jitted by local spin/valence shapes, independent of
        # global vertex labels. An enclosing whole-operator jit would compile
        # those large stages again for every vertex in a VQS objective list.
        if self._kernels and hasattr(self._kernels[0], "special"):
            return self._get_conn_padded_batch_kernel(states_2d)
        return super()._get_conn_padded_direct(states_2d)

    def _get_conn_padded_kernel(self, state):
        if not self._kernels:
            return state[None, :], jnp.zeros((1,), dtype=self.dtype)
        columns = ()
        kernel = self._kernels[0]
        if hasattr(kernel, "special") and self.adjoint_flag:
            local = kernel.vertex_edges[kernel.special]
            sites = kernel.channel_sites[kernel.special]
            spins = state[jnp.asarray(local)]
            path = state_path(spins, state[jnp.asarray(sites, dtype=jnp.int32)])
            columns = adjoint_columns(
                spins, path, kernel.logs, kernel.cutoff, kernel.triples, kernel.volume
            )
        return self._connected_with_columns(state, columns)

    def _get_conn_padded_batch_kernel(self, states_2d):
        if not self._kernels or not hasattr(self._kernels[0], "special"):
            return super()._get_conn_padded_batch_kernel(states_2d)
        kernel = self._kernels[0]
        columns = ()
        factors = cached_vertex_factors(states_2d, self._kernels)
        if factors is None and self.adjoint_flag:
            local = kernel.vertex_edges[kernel.special]
            sites = kernel.channel_sites[kernel.special]
            spins = states_2d[:, jnp.asarray(local)]
            paths = jax.vmap(state_path)(
                spins, states_2d[:, jnp.asarray(sites, dtype=jnp.int32)]
            )
            columns = cached_adjoint_columns(
                spins,
                paths,
                kernel.logs,
                cutoff=kernel.cutoff,
                triples=kernel.triples,
                volume=kernel.volume,
            )
        states, values = [], []
        for i, (kernel, weight) in enumerate(
            zip(self._kernels, self._weights, strict=True)
        ):
            xp, mels = kernel.apply_batch(
                states_2d, columns, () if factors is None else factors[i]
            )
            states.append(xp)
            values.append(self._coefficient * weight * mels)
        return jnp.concatenate(states, axis=1), jnp.concatenate(values, axis=1)

    def _compact_connection_kernels(self, rows):
        if (
            not self._kernels
            or hasattr(self._kernels[0], "special")
            or not self.hilbert.two_j_max
        ):
            return None
        return compact_table_kernels(
            self._kernels, self._coefficient, self._weights, rows
        )

    def get_conn_compact(self, states):
        """Pack transitions from a batch of constraint rows for eager evaluation.

        Args:
            states: Array of shape `(batch, hilbert.size)` containing the
                spin networks that label the matrix rows.

        Returns:
            A tuple of target configurations, weighted matrix elements and
            source row indices. Distinct contributions to the same target
            keep separate slots, and padding has zero weight. A return value
            of `None` selects the padded path, including during tracing or
            for input spanning several devices.
        """
        if (
            isinstance(states, jax.core.Tracer)
            or len(states.devices()) != 1
            or not self._kernels
        ):
            return None
        if not hasattr(self._kernels[0], "special"):
            if self.hilbert.two_j_max == 0:
                return None
            return compact_table_connections(
                self._kernels, states, self._coefficient, self._weights
            )
        kernel = self._kernels[0]
        columns = ()
        factors = cached_vertex_factors(states, self._kernels)
        if factors is not None and _use_fused_preparation(states):
            return _cached_compact_connections(
                states, self._kernels, factors, self._coefficient, self._weights
            )
        if factors is None and self.adjoint_flag:
            spins = states[:, jnp.asarray(kernel.vertex_edges[kernel.special])]
            paths = jax.vmap(state_path)(
                spins,
                states[
                    :,
                    jnp.asarray(kernel.channel_sites[kernel.special], dtype=jnp.int32),
                ],
            )
            columns = cached_adjoint_columns(
                spins,
                paths,
                kernel.logs,
                cutoff=kernel.cutoff,
                triples=kernel.triples,
                volume=kernel.volume,
            )
        connected, values, owners, total = [], [], [], 0
        for i, (kernel, weight) in enumerate(
            zip(self._kernels, self._weights, strict=True)
        ):
            xp, mels, rows, count = kernel.compact(
                states, columns, () if factors is None else factors[i]
            )
            connected.append(xp)
            values.append(self._coefficient * weight * mels)
            owners.append(rows)
            total += count
        capacity = 1 << (max(total, 1) - 1).bit_length()
        return _pack_loop_connections(
            tuple(connected), tuple(values), tuple(owners), capacity=capacity
        )

    def _connected_with_columns(self, state, columns):
        states, values = [], []
        for kernel, weight in zip(self._kernels, self._weights, strict=True):
            xp, mels = (
                kernel.apply(state, columns)
                if hasattr(kernel, "special")
                else kernel.apply(state)
            )
            states.append(xp)
            values.append(self._coefficient * weight * mels)
        return jnp.concatenate(states), jnp.concatenate(values)


Thiemann3p1VertexConstraintOperator = EuclideanVertexConstraint
"""Alias for [`EuclideanVertexConstraint`][neuralqx.operator.prebuilt.su2.EuclideanVertexConstraint]."""
