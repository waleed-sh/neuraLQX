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


"""Fundamental open-edge holonomies with both endpoint magnetic indices."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
from neuralqx.utils.errors import NeuralqxIndexError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field
from neuralqx.utils.typing import Edge

from ._tables import SU2Operator
from ._tables import require_su2


def _fundamental_cg(j, m, a, target):
    """Fundamental Condon-Shortley Clebsch-Gordan coefficient with all labels doubled."""
    j = j.astype(jnp.float64)
    upper = jnp.sqrt(jnp.maximum(j + a * m + 2, 0) / (2 * (j + 1)))
    lower = -a * jnp.sqrt(jnp.maximum(j - a * m, 0) / (2 * (j + 1)))
    return jnp.where(target == j + 1, upper, lower)


class EdgeHolonomyOperator(SU2Operator):
    r"""One fundamental holonomy component on a Peter-Weyl link Hilbert space.

    The operator multiplies by $D^{1/2}_{ab}(h_e)$ and projects the result
    to the spin cutoff. Coupling to spin $1/2$ gives at most two target
    spins per row. The scalar adjoint conjugates the chosen component. The
    matrix adjoint also exchanges its endpoint indices, giving the $(a,b)$
    component of $h_e^{-1}$. Projection preserves these adjoint relations
    and can remove a branch at the cutoff.

    Attributes:
        hilbert (SU2PeterWeylHilbert): SU(2) Hilbert space with both magnetic
            indices stored on each link.
        edge (Edge): Directed edge, supplied as a graph edge or zero-based
            edge index. Reversing the edge selects the inverse holonomy.
        two_a (int): Doubled row magnetic index, either -1 or +1. Defaults to `1`.
        two_b (int): Doubled column magnetic index, either -1 or +1. Defaults to `1`.
        adjoint_flag (bool): Conjugate the selected scalar component when
            true. Defaults to `False`.
    """

    edge: Any = field(static=True)
    two_a: int = field(static=True, default=1)
    two_b: int = field(static=True, default=1)
    adjoint_flag: bool = field(static=True, default=False)
    _site: int = field(static=True, init=False, default=0)
    _reverse: bool = field(static=True, init=False, default=False)

    def __post_init__(self):
        if not isinstance(self.hilbert, SU2PeterWeylHilbert):
            raise NeuralqxTypeError(
                "Open holonomies require SU2PeterWeylHilbert, with magnetic indices."
            )
        for value in (self.two_a, self.two_b):
            if isinstance(value, bool) or value not in (-1, 1):
                raise NeuralqxValueError(
                    "two_a and two_b must be doubled magnetic indices -1 or +1."
                )
        if isinstance(self.edge, bool):
            raise NeuralqxTypeError("An edge index cannot be bool.")
        if isinstance(self.edge, int):
            if not 0 <= self.edge < len(self.hilbert.graph.edges):
                raise NeuralqxIndexError("Edge index out of range.")
            edge = self.hilbert.graph.edges[self.edge]
        else:
            edge = Edge.from_like(self.edge)
        site = self.hilbert.graph.edge_to_index(edge)
        object.__setattr__(self, "edge", edge)
        object.__setattr__(self, "_site", site)
        object.__setattr__(self, "_reverse", edge != self.hilbert.graph.edges[site])
        super().__post_init__()

    @property
    def dtype(self):
        """Real 64-bit dtype of the matrix elements in this basis."""
        return jnp.float64

    @property
    def max_conn_size(self):
        """Two slots for the two possible fundamental fusion channels."""
        return 2

    @property
    def is_hermitian(self):
        """Return true at zero spin cutoff, where the projected action vanishes."""
        return self.hilbert.two_j_max == 0

    @property
    def adjoint(self):
        """Return the scalar adjoint with the same endpoint indices."""
        return self.replace(adjoint_flag=not self.adjoint_flag)

    @property
    def matrix_adjoint_component(self):
        r"""Return the $(a,b)$ component of the matrix adjoint, $\overline{h_{ba}}$."""
        return self.replace(
            two_a=self.two_b, two_b=self.two_a, adjoint_flag=not self.adjoint_flag
        )

    def gauge_projection(self, hilbert):
        r"""Project this open component onto gauge invariant spin networks.

        Acting on an invariant state creates a fundamental gauge charge at
        each distinct endpoint. Independent gauge averaging there gives
        $P_G h_{ab} P_G=0$.

        Args:
            hilbert: Gauge invariant SU(2) Hilbert space on the same graph
                with the same doubled-spin cutoff.

        Returns:
            A zero computational operator acting on the supplied Hilbert space.

        Raises:
            ValueError: The graph or cutoff differs, or the graph contains a
                self-loop whose two endpoints cannot be averaged independently.
        """
        from .holonomy import HolonomyOperator

        require_su2(hilbert)
        if (
            hilbert.graph != self.hilbert.graph
            or hilbert.two_j_max != self.hilbert.two_j_max
        ):
            raise NeuralqxValueError(
                "Gauge projection requires the same graph and spin cutoff."
            )
        if self.edge.start == self.edge.end:
            raise NeuralqxValueError(
                "Independent endpoint gauge averaging does not apply to self-loops."
            )
        return 0.0 * HolonomyOperator(hilbert, ())

    def _get_conn_padded_kernel(self, state):
        a, b = self.two_a, self.two_b
        conjugate = self.adjoint_flag
        # Reversing the edge takes a matrix adjoint. Scalar conjugation then
        # reverses both magnetic labels and contributes the SU(2) phase.
        if self._reverse:
            a, b, conjugate = b, a, not conjugate
        phase = 1
        if conjugate:
            phase = 1 if a == b else -1
            a, b = -a, -b
        J, M, N = self.hilbert.decode(state[self._site])
        j = J + jnp.asarray([-1, 1], dtype=jnp.int32)
        # The supplied state labels the bra of the row. Subtract the spinor
        # indices to recover the ket labels entering the two CG coefficients.
        m, n = M - a, N - b
        indices = self.hilbert.encode(j, m, n)
        safe_j = jnp.maximum(j, 0)
        values = (
            phase
            * jnp.sqrt((safe_j.astype(jnp.float64) + 1) / (J + 1))
            * _fundamental_cg(safe_j, m, a, J)
            * _fundamental_cg(safe_j, n, b, J)
        )
        valid = indices >= 0
        xp = jnp.broadcast_to(state, (2, state.shape[0]))
        xp = xp.at[:, self._site].set(jnp.where(valid, indices, state[self._site]))
        return xp, jnp.where(valid, values, 0.0)


__all__ = ["EdgeHolonomyOperator"]
