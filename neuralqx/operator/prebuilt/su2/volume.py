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


"""Ashtekar-Lewandowski volume on spin networks and in a single intertwiner space."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
import numpy as np

from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from ._quadrature import _sparse_action
from ._quadrature import _validate_srq
from ._quadrature import srq_action
from ._recoupling import density
from ._recoupling import paths
from ._recoupling import spectral_volume
from ._tables import CompilationBudget
from ._tables import SU2Operator
from ._tables import locate
from ._tables import real_positive
from ._tables import recompile
from ._tables import sector_layout
from ._tables import vertex_data


class VertexVolumeAction(Struct):
    r"""Volume acting on the intertwiner coefficients of one fixed-spin vertex.

    The incident spins determine the invariant coupling paths. The orientation
    of each leg triple enters the Hermitian density $Q$. On this space the
    volume is $v_0\sqrt{|Q|}$. Every component of the input and output vectors
    refers to the corresponding entry of `channels`.

    Attributes:
        spins (tuple[int, ...]): Nonnegative integers $2j$ in incident-leg
            order. They must admit at least one coupling to total spin zero.
        triples (tuple): Tuples `(i, j, k, sign)` with zero-based leg positions
            `i < j < k` and orientation sign -1, 0 or +1. Each triple may
            occur once. Omitted triples contribute zero.
        order (int): Quadrature half-width, giving `2 * order + 1` shifted
            systems. Defaults to `96`.
        step (float): Positive spacing of the nodes in log shift. Defaults to `0.75`.
        rtol (float): Relative residual tolerance for the shifted solves. Defaults to `1e-12`.
        maxiter (int): Maximum conjugate gradient iterations. Defaults to `256`.
        method (str): The default `"srq"` applies shifted resolvent quadrature
            using sparse density products. `"spectral"` diagonalises this
            sector. `"auto"` chooses using the intertwiner dimension.
        spectral_max_dimension (int): Largest dimension diagonalised in
            automatic mode. Defaults to `64`.
        volume_scale (float): Positive multiplier $v_0$ for the volume
            action. Defaults to `1.0`.

    Examples:
        Four spin-$1/2$ legs have two invariant coupling paths. Their stored
        doubled intermediate spins specify the vector ordering.

        >>> from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
        >>> action = VertexVolumeAction((1, 1, 1, 1), ((0, 1, 2, 1),), method="spectral")
        >>> action.channels
        ((0,), (2,))
        >>> value, residuals = action.apply([1.0, 0.0])
        >>> value.shape, residuals.shape
        ((2,), (0,))
    """

    spins: tuple[int, ...] = field(static=True)
    triples: tuple[tuple[int, int, int, int], ...] = field(static=True)
    order: int = field(static=True, default=96)
    step: float = field(static=True, default=0.75)
    rtol: float = field(static=True, default=1e-12)
    maxiter: int = field(static=True, default=256)
    method: str = field(static=True, default="srq")
    spectral_max_dimension: int = field(static=True, default=64)
    volume_scale: float = field(static=True, default=1.0)
    _rows: Any = field(init=False, default=None)
    _columns: Any = field(init=False, default=None)
    _values: Any = field(init=False, default=None)
    _bound: Any = field(init=False, default=None)
    _dense_volume: Any = field(init=False, default=None)
    channels: tuple = field(static=True, init=False, default=())
    """Stored intermediate doubled spins for each coefficient-vector position."""

    def replace(self, **updates):
        """Rebuild the sector action with the supplied constructor arguments.

        Changing spins or orientations also rebuilds the density and channel
        ordering. Omitted arguments retain their current values.
        """
        return recompile(self, updates)

    def __post_init__(self):
        if any(
            isinstance(j, bool) or not isinstance(j, int) or j < 0 for j in self.spins
        ):
            raise NeuralqxValueError(
                "spins must contain nonnegative doubled-spin integers."
            )
        for i, j, k, sign in self.triples:
            if not 0 <= i < j < k < len(self.spins) or sign not in (-1, 0, 1):
                raise NeuralqxValueError(
                    "triples must be (i,j,k,sign), i<j<k, with sign in {-1,0,1}."
                )
        if len({t[:3] for t in self.triples}) != len(self.triples):
            raise NeuralqxValueError("Duplicate orientation triples.")
        _validate_srq(self.order, self.step, self.rtol, self.maxiter)
        from ._volume_compile import VolumeEvaluation

        VolumeEvaluation(
            self.method,
            self.order,
            self.step,
            self.rtol,
            self.maxiter,
            self.spectral_max_dimension,
        )
        real_positive(self.volume_scale, "volume_scale")
        q = density(self.spins, self.triples).tocoo()
        if q.shape[0] == 0:
            raise NeuralqxValueError(
                "The supplied spins have no invariant intertwiner."
            )
        if self.method == "spectral" or (
            self.method == "auto" and q.shape[0] <= self.spectral_max_dimension
        ):
            object.__setattr__(self, "_dense_volume", jnp.asarray(spectral_volume(q)))
        object.__setattr__(self, "_rows", jnp.asarray(q.row, dtype=jnp.int32))
        object.__setattr__(self, "_columns", jnp.asarray(q.col, dtype=jnp.int32))
        object.__setattr__(self, "_values", jnp.asarray(q.data))
        object.__setattr__(
            self,
            "_bound",
            jnp.asarray(np.max(np.asarray(abs(q).sum(axis=1)), initial=0.0)),
        )
        object.__setattr__(
            self,
            "channels",
            tuple(p[1:-2] if len(p) >= 4 else () for p in paths(self.spins)),
        )

    def apply_q(self, vector):
        """Apply the unscaled oriented density to one coefficient vector.

        Args:
            vector: One-dimensional coefficients in the order of `channels`.

        Returns:
            The vector $Qb$ in the same basis. The volume scale enters only
            the subsequent volume action.
        """
        vector = jnp.asarray(vector)
        if vector.shape != (len(self.channels),):
            raise NeuralqxValueError(
                f"Expected a coefficient vector of length {len(self.channels)}."
            )
        return _sparse_action(self._rows, self._columns, self._values, vector)

    def apply(self, vector):
        r"""Apply $v_0\sqrt{|Q|}$ to one intertwiner coefficient vector.

        Args:
            vector: One-dimensional coefficients in the order of `channels`.

        Returns:
            The volume vector and an array of recomputed relative residuals.
            Quadrature returns one residual for each of the `2 * order + 1`
            shifts. Spectral evaluation returns an empty residual array.
            The residuals measure the linear solves. Quadrature accuracy also
            depends on the order and spacing.
        """
        vector = jnp.asarray(vector)
        if vector.shape != (len(self.channels),):
            raise NeuralqxValueError(
                f"Expected a coefficient vector of length {len(self.channels)}."
            )
        if self._dense_volume is not None:
            return self.volume_scale * (self._dense_volume @ vector), jnp.zeros((0,))
        value, residuals = srq_action(
            self.apply_q,
            vector,
            self._bound,
            order=self.order,
            step=self.step,
            rtol=self.rtol,
            maxiter=self.maxiter,
        )
        return self.volume_scale * value, residuals


class VolumeOperator(SU2Operator):
    r"""Ashtekar-Lewandowski volume at one vertex of a spin network.

    For oriented incident legs the density is
    $Q_v=\tfrac18\sum_{i<j<k}\epsilon_{ijk}
    \mathbf J_i\cdot(\mathbf J_j\times\mathbf J_k)$.
    The volume $v_0\sqrt{|Q_v|}$ preserves the edge spins and can mix the
    intertwiner labels at this vertex. A connected row therefore needs only
    the channel choices of the incident spin sector.

    Attributes:
        hilbert (SU2GaugeInvariantHilbert): Gauge invariant SU(2) Hilbert
            space supplying the spin layout and graph orientations.
        vertex (Any): Graph vertex identifier or zero-based layout position.
        volume_scale (float): Positive volume unit $v_0$. The default
            `1.0` measures volume in units of $(8\pi|\gamma|\ell_P^2)^{3/2}$.
        method (str): `"spectral"` precomputes volume blocks for the local spin
            assignments. `"srq"` uses shifted resolvent quadrature for the
            sectors encountered. The default `"auto"` evaluates encountered sectors
            spectrally up to the dimension limit and uses quadrature above it.
        spectral_max_dimension (int): Largest dimension diagonalised in
            automatic mode. Defaults to `64`. Zero selects quadrature.
        budget (CompilationBudget): Limits for local dimensions, tables and
            row width. Defaults to [`CompilationBudget()`][neuralqx.operator.prebuilt.su2.CompilationBudget].
        srq_order (int): Quadrature half-width, giving `2 * srq_order + 1`
            shifts. Defaults to `96`.
        srq_step (float): Positive spacing of the nodes in log shift. Defaults to `0.75`.
        solve_rtol (float): Relative residual tolerance for the shifted systems.
            Defaults to `1e-12`.
        solve_maxiter (int): Maximum conjugate gradient iterations. Defaults to `256`.
    """

    vertex: Any = field(static=True)
    volume_scale: float = field(static=True, default=1.0)
    method: str = field(static=True, default="auto")
    spectral_max_dimension: int = field(static=True, default=64)
    budget: CompilationBudget = field(static=True, default=CompilationBudget())
    srq_order: int = field(static=True, default=96)
    srq_step: float = field(static=True, default=0.75)
    solve_rtol: float = field(static=True, default=1e-12)
    solve_maxiter: int = field(static=True, default=256)
    _edges: tuple = field(static=True, init=False, default=())
    _sites: tuple = field(static=True, init=False, default=())
    _channels: Any = field(init=False, default=None)
    _valid: Any = field(init=False, default=None)
    _blocks: Any = field(init=False, default=None)
    _triples: tuple = field(static=True, init=False, default=())
    _capacity: int = field(static=True, init=False, default=0)

    def __post_init__(self):
        _, edges, sites, triples = vertex_data(self.hilbert, self.vertex)
        real_positive(self.volume_scale, "volume_scale")
        if self.method not in ("auto", "spectral", "srq"):
            raise NeuralqxValueError("method must be auto, spectral, or srq.")
        from ._volume_compile import VolumeEvaluation

        VolumeEvaluation(
            self.method,
            self.srq_order,
            self.srq_step,
            self.solve_rtol,
            self.solve_maxiter,
            self.spectral_max_dimension,
        )
        _validate_srq(
            self.srq_order, self.srq_step, self.solve_rtol, self.solve_maxiter
        )
        if self.method != "spectral":
            from ._runtime_recoupling import path_shape

            # Runtime rows still need a static width for JAX. Bound one
            # sector's channel space before any sampled spin labels are known.
            cap = int(
                np.prod(path_shape(self.hilbert.two_j_max, len(edges), 0), dtype=object)
            )
            self.budget.check("volume connections", cap, self.budget.max_connections)
            self.budget.check(
                "volume sector padding", cap, self.budget.max_sector_dimension
            )
            object.__setattr__(self, "_edges", edges)
            object.__setattr__(self, "_sites", sites)
            object.__setattr__(self, "_triples", triples)
            object.__setattr__(self, "_capacity", cap)
            super().__post_init__()
            return
        sectors, _, channels, valid = sector_layout(
            self.hilbert.two_j_max, len(edges), self.budget
        )
        count, cap = valid.shape
        self.budget.check("volume connections", cap, self.budget.max_connections)
        object.__setattr__(self, "_edges", edges)
        object.__setattr__(self, "_sites", sites)
        object.__setattr__(self, "_channels", jnp.asarray(channels))
        object.__setattr__(self, "_valid", jnp.asarray(valid))
        self.budget.check(
            "volume block entries", count * cap * cap, self.budget.max_table_entries
        )
        blocks = np.zeros((count, cap, cap))
        for idx, spins in enumerate(sectors):
            q = density(spins, triples)
            n = q.shape[0]
            blocks[idx, :n, :n] = spectral_volume(q)
        object.__setattr__(self, "_blocks", jnp.asarray(blocks))
        super().__post_init__()

    @property
    def dtype(self):
        """Real 64-bit dtype of the volume matrix elements."""
        return jnp.float64

    @property
    def max_conn_size(self):
        """Number of padded target intertwiner slots per configuration."""
        return self._capacity if self.method != "spectral" else self._valid.shape[1]

    @property
    def is_hermitian(self):
        """The spectral absolute value and its square root are Hermitian."""
        return True

    @property
    def adjoint(self):
        """Return this self-adjoint vertex volume."""
        return self

    def fixed_sector_action(self, state, *, method="srq", **kwargs):
        """Build a fixed-spin action using this vertex's oriented leg triples.

        Args:
            state: One admissible spin network of shape `(hilbert.size,)`.
                Its incident edge labels select the sector.
            method: Evaluation method for the new action. Defaults to `"srq"`
                independently of the method used for graph rows.
            **kwargs: Overrides for the sector action, such as `order`,
                `step`, `rtol`, `maxiter` or `volume_scale`. Other settings
                are inherited from this operator.

        Returns:
            A [`VertexVolumeAction`][neuralqx.operator.prebuilt.su2.VertexVolumeAction]
            whose `channels` order the coefficients of this sector.

        Raises:
            ValueError: The input has the wrong shape or is inadmissible.
        """
        state = np.asarray(state)
        if state.shape != (self.hilbert.size,) or not bool(
            self.hilbert.is_valid(state)
        ):
            raise NeuralqxValueError("Expected one admissible spin-network state.")
        _, edges, _, triples = vertex_data(self.hilbert, self.vertex)
        options = dict(
            method=method,
            order=self.srq_order,
            step=self.srq_step,
            rtol=self.solve_rtol,
            maxiter=self.solve_maxiter,
            spectral_max_dimension=self.spectral_max_dimension,
            volume_scale=self.volume_scale,
        )
        options.update(kwargs)
        return VertexVolumeAction(
            spins=tuple(int(state[e]) for e in edges), triples=triples, **options
        )

    def row_with_diagnostics(self, state):
        """Evaluate one padded volume row and report its shifted-solve residuals.

        Args:
            state: One spin network configuration of shape `(hilbert.size,)`.

        Returns:
            Target configurations of shape `(max_conn_size, hilbert.size)`,
            their scaled matrix elements, and a residual array. Unused slots
            contain the input configuration and a zero matrix element.
            Explicit `"srq"` evaluation reports one relative residual per
            shift. A failed solve produces nonfinite active matrix elements.
            Both `"spectral"` and `"auto"` return an empty residual array,
            including when automatic evaluation uses quadrature internally.
        """
        state = jnp.asarray(state)
        if self.method == "auto":
            xp, mels = self._get_conn_padded_batch_kernel(state[None, :])
            return xp[0], mels[0], jnp.zeros((0,))
        if self.method == "srq":
            from ._runtime_holonomy import invariant_volume_rows
            from ._volume_compile import VolumeEvaluation

            config = VolumeEvaluation(
                self.method,
                self.srq_order,
                self.srq_step,
                self.solve_rtol,
                self.solve_maxiter,
                self.spectral_max_dimension,
            )
            key = state[jnp.asarray((*self._edges, *self._sites), dtype=jnp.int32)]
            channels, rows, valid, residuals = invariant_volume_rows(
                key[None, :],
                degree=len(self._edges),
                cutoff=self.hilbert.two_j_max,
                triples=self._triples,
                volume=config,
                diagnostics=True,
            )
            channels, row, mask, residuals = (
                channels[0],
                rows[0],
                valid[0],
                residuals[0],
            )
        else:
            sector, index, ok = locate(
                state,
                self._edges,
                self._sites,
                self.hilbert.two_j_max,
                self._channels,
                self._valid,
            )
            channels, row = self._channels[sector], self._blocks[sector, index]
            mask, residuals = ok & self._valid[sector], jnp.zeros((0,))
        xp = jnp.broadcast_to(state, (self.max_conn_size, state.shape[0]))
        xp = xp.at[:, jnp.asarray(self._sites, dtype=jnp.int32)].set(channels)
        xp = jnp.where(mask[:, None], xp, state[None, :])
        return xp, jnp.where(mask, self.volume_scale * row, 0.0), residuals

    def _get_conn_padded_kernel(self, state):
        xp, mels, _ = self.row_with_diagnostics(state)
        return xp, mels

    def _get_conn_padded_direct(self, states_2d):
        if self.method != "spectral":
            return self._get_conn_padded_batch_kernel(states_2d)
        return super()._get_conn_padded_direct(states_2d)

    def _get_conn_padded_batch_kernel(self, states):
        if self.method == "spectral":
            return super()._get_conn_padded_batch_kernel(states)
        from ._cache import cached_map
        from ._runtime_holonomy import invariant_volume_rows
        from ._volume_compile import VolumeEvaluation

        config = VolumeEvaluation(
            self.method,
            self.srq_order,
            self.srq_step,
            self.solve_rtol,
            self.solve_maxiter,
            self.spectral_max_dimension,
        )
        keys = states[:, jnp.asarray((*self._edges, *self._sites), dtype=jnp.int32)]
        channels, rows, valid = cached_map(
            keys,
            lambda k, _: invariant_volume_rows(
                k,
                degree=len(self._edges),
                cutoff=self.hilbert.two_j_max,
                triples=self._triples,
                volume=config,
            ),
            token=(
                "volume",
                len(self._edges),
                self.hilbert.two_j_max,
                self._triples,
                config,
            ),
        )
        xp = jnp.broadcast_to(
            states[:, None, :], (len(states), self.max_conn_size, self.hilbert.size)
        )
        xp = xp.at[:, :, jnp.asarray(self._sites, dtype=jnp.int32)].set(channels)
        return jnp.where(valid[:, :, None], xp, states[:, None, :]), jnp.where(
            valid, self.volume_scale * rows, 0.0
        )
