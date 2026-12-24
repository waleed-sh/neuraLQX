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


"""Graph-preserving fundamental Wilson loops on normalized spin networks."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field
from neuralqx.utils.typing import Edge

from ._holonomy.cycles import resolve_cycle
from ._holonomy.table_kernel import LoopKernel as LoopKernel
from ._holonomy.table_kernel import compile_loop
from ._holonomy.table_packing import (
    _pack_table_connections_unrolled as _pack_table_connections_unrolled,
)
from ._holonomy.table_packing import (
    _pack_uniform_table_connections as _pack_uniform_table_connections,
)
from ._holonomy.table_packing import compact_table_connections
from ._holonomy.table_packing import compact_table_kernels
from ._holonomy.table_packing import pack_table_connections as pack_table_connections
from ._holonomy.table_packing import table_amplitudes as table_amplitudes
from ._holonomy.vertices import adjoint_table as adjoint_table
from ._holonomy.vertices import vertex_table as vertex_table
from ._tables import CompilationBudget
from ._tables import SU2Operator
from ._tables import locate as locate
from ._tables import prefer_sector_backend
from ._tables import require_su2 as require_su2
from ._tables import sector_layout as sector_layout
from ._tables import vertex_data as vertex_data
from ._volume_compile import DEFAULT_VOLUME_EVALUATION as DEFAULT_VOLUME_EVALUATION


class HolonomyOperator(SU2Operator):
    r"""Fundamental Wilson loop on a gauge invariant spin network.

    The operator is $P\,\mathrm{tr}_{1/2}(h_\ell)P$, where $P$ projects
    onto the allowed edge spins. Each traversed edge fuses with spin $1/2$,
    and the intertwiners at the loop vertices recouple. The trace is
    unnormalised, so the empty loop gives twice the identity. The fundamental
    SU(2) character is real and the projected operator is self-adjoint.

    Attributes:
        hilbert (SU2GaugeInvariantHilbert): Gauge invariant SU(2) Hilbert
            space on the graph of the loop.
        loop (tuple[Edge, ...]): Directed traversal, supplied as a graph loop
            or ordered sequence of edges or edge indices. A nonempty path
            must close without revisiting a vertex or edge.
        budget (CompilationBudget): Limits for local data and padded row width.
            Defaults to [`CompilationBudget()`][neuralqx.operator.prebuilt.su2.CompilationBudget].
        backend (str): `"table"` precomputes local recoupling tables. `"sector"`
            evaluates factors for sampled spin sectors. The default `"auto"`
            chooses from the estimated table size and the budget.
    """

    loop: Any = field(static=True)
    budget: CompilationBudget = field(static=True, default=CompilationBudget())
    backend: str = field(static=True, default="auto")
    _kernel: Any = field(init=False, default=None)

    def __post_init__(self):
        edges, directions, vertices = resolve_cycle(self.hilbert, self.loop)
        # Preserve traversal as directed Edge tokens for replacement/serialization.
        directed = tuple(
            (
                self.hilbert.graph.edges[e]
                if d > 0
                else Edge(
                    self.hilbert.graph.edges[e].end,
                    self.hilbert.graph.edges[e].start,
                    self.hilbert.graph.edges[e].key,
                )
            )
            for e, d in zip(edges, directions, strict=True)
        )
        object.__setattr__(self, "loop", directed)
        if self.backend not in ("auto", "sector", "table"):
            raise NeuralqxValueError("backend must be auto, sector, or table.")
        sector = self.backend == "sector" or (
            self.backend == "auto"
            and prefer_sector_backend(self.hilbert, self.budget, vertices)
        )
        compiler = compile_loop
        if edges and sector:
            from ._runtime_holonomy import compile_sector_loop

            compiler = compile_sector_loop
        object.__setattr__(
            self,
            "_kernel",
            compiler(self.hilbert, edges, directions, vertices, self.budget),
        )
        super().__post_init__()

    @property
    def dtype(self):
        """Real 64-bit dtype of the Wilson loop matrix elements."""
        return jnp.float64

    @property
    def max_conn_size(self):
        """Number of padded target slots in one compiled loop row."""
        return self._kernel.capacity

    @property
    def is_hermitian(self):
        """Return true for the real fundamental SU(2) character."""
        return True

    @property
    def adjoint(self):
        """Return this self-adjoint Wilson loop."""
        return self

    def _get_conn_padded_kernel(self, state):
        return self._kernel.apply(state)

    def _get_conn_padded_direct(self, states_2d):
        if hasattr(self._kernel, "special"):
            return self._kernel.apply_batch(states_2d)
        return super()._get_conn_padded_direct(states_2d)

    def _compact_connection_kernels(self, rows):
        if (
            hasattr(self._kernel, "special")
            or not self._kernel.edges
            or not self._kernel.cutoff
        ):
            return None
        return compact_table_kernels((self._kernel,), 1.0, (1.0,), rows)

    def get_conn_compact(self, states):
        """Collect the nonzero transitions of an eager batch of loop rows.

        Args:
            states: Array of shape `(batch, hilbert.size)` containing the
                spin network configurations that label the matrix rows.

        Returns:
            A tuple of target configurations, matrix elements and source row
            indices. Extra slots have zero matrix element. A return value of
            `None` selects padded evaluation for traced or multi-device input,
            or when the table backend skips packing a small or trivial row.
        """
        if isinstance(states, jax.core.Tracer) or len(states.devices()) != 1:
            return None
        if not hasattr(self._kernel, "special"):
            if not self._kernel.edges or self._kernel.cutoff == 0:
                return None
            return compact_table_connections((self._kernel,), states, 1.0, (1.0,))
        xp, mels, rows, _ = self._kernel.compact(states)
        return xp, mels, rows

    @jax.jit
    def get_conn_offdiagonal_degrees(self, states):
        """Count distinct off-diagonal targets without constructing their states.

        A simple fundamental loop changes every loop edge by one doubled-spin
        unit. Its nonzero spin branches and channel choices label distinct
        targets, so counting nonzero amplitudes is sufficient. The empty loop
        and the zero cutoff have no off-diagonal connections.

        Args:
            states: One configuration or a batch, with the Hilbert space
                sites on the last axis.

        Returns:
            An integer count for each configuration, with the leading shape
            of `states`.
        """
        if not self._kernel.edges or self._kernel.cutoff == 0:
            return jnp.zeros(states.shape[:-1], dtype=jnp.int32)
        flat = states.reshape((-1, self.hilbert.size))
        if hasattr(self._kernel, "special"):
            _, factors, masks, valid = self._kernel._factors_batch(flat)
            values, _ = self._kernel._amplitudes(flat, factors, masks, valid)
        else:
            values = jax.vmap(self._kernel.amplitudes)(flat)
        return (
            jnp.count_nonzero(values, axis=-1)
            .astype(jnp.int32)
            .reshape(states.shape[:-1])
        )


WilsonLoopOperator = HolonomyOperator
"""Alias for the fundamental [`HolonomyOperator`][neuralqx.operator.prebuilt.su2.HolonomyOperator]."""

LoopHolonomyOperator = HolonomyOperator
"""Alias for the closed-loop [`HolonomyOperator`][neuralqx.operator.prebuilt.su2.HolonomyOperator]."""
