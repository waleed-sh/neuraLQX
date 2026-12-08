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


"""SU(2) area for transverse punctures away from graph vertices."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field

from ._tables import SU2Operator
from ._tables import real_positive
from ._tables import require_su2


class AreaOperator(SU2Operator):
    r"""Area of a surface that punctures graph edges away from their vertices.

    On a spin network the area eigenvalue is
    $A(S)=a_0\sum_{p\in S}\sqrt{j_p(j_p+1)}$. Each occurrence of an edge
    contributes one transverse puncture. An empty surface has zero area.
    Intersections at graph vertices require additional flux data.

    Attributes:
        hilbert (SU2GaugeInvariantHilbert): Gauge invariant SU(2) Hilbert space
            carrying the edge spins.
        surface (tuple): Graph edges or edge indices, one per puncture.
        area_scale (float): Positive area unit $a_0$. The default `1.0`
            measures area in units of $8\pi|\gamma|\ell_P^2$.
        power (int): The default `1` gives the area. Use `2` for the square
            of the total area.
    """

    surface: tuple[Any, ...] = field(static=True)
    area_scale: float = field(static=True, default=1.0)
    power: int = field(static=True, default=1)
    _sites: tuple[int, ...] = field(static=True, init=False, default=())

    def __post_init__(self):
        require_su2(self.hilbert)
        if isinstance(self.power, bool) or self.power not in (1, 2):
            raise NeuralqxValueError("power must be 1 or 2.")
        real_positive(self.area_scale, "area_scale")
        object.__setattr__(self, "surface", tuple(self.surface))
        if any(isinstance(edge, bool) for edge in self.surface):
            raise NeuralqxTypeError("Edge indices must not be bool.")
        sites = tuple(self.hilbert.edge_to_site(edge) for edge in self.surface)
        for site in sites:
            self.hilbert.layout.edge_site(site)
        object.__setattr__(self, "_sites", sites)
        super().__post_init__()

    @property
    def dtype(self):
        """Real 64-bit dtype of the area eigenvalues."""
        return jnp.float64

    @property
    def max_conn_size(self):
        """One diagonal slot per configuration, including for a zero eigenvalue."""
        return 1

    @property
    def is_hermitian(self):
        """The area and its square have real eigenvalues."""
        return True

    @property
    def is_diagonal(self):
        """The area acts diagonally in the spin network basis."""
        return True

    @property
    def adjoint(self):
        """Return this self-adjoint operator."""
        return self

    def _get_conn_padded_kernel(self, state):
        # Edge sites store 2j. Keeping repeated sites counts the multiplicity
        # of punctures before the requested power is taken.
        j = state[jnp.asarray(self._sites, dtype=jnp.int32)].astype(self.dtype) / 2
        area = self.area_scale * jnp.sum(jnp.sqrt(j * (j + 1)))
        return state[None, :], jnp.asarray([area**self.power])
