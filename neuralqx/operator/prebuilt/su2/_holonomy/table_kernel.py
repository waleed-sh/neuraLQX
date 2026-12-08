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


"""Compile vertex tables and assemble their products into connected Wilson loop rows."""

from __future__ import annotations

from itertools import product
from typing import Any

import jax.numpy as jnp
import numpy as np

from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from .._tables import locate
from .._tables import sector_layout
from .._tables import vertex_data
from .._volume_compile import DEFAULT_VOLUME_EVALUATION
from .vertices import adjoint_table
from .vertices import vertex_table


class LoopKernel(Struct):
    """Fused connected rows of a product of vertex intertwiners."""

    edges: tuple = field(static=True)
    vertex_edges: tuple = field(static=True)
    channel_sites: tuple = field(static=True)
    incoming: tuple = field(static=True)
    outgoing: tuple = field(static=True)
    cutoff: int = field(static=True)
    sign: int = field(static=True)
    channels: tuple
    valid: tuple
    tables: tuple
    shifts: Any
    choices: Any
    target_layout: tuple = field(default=())

    @property
    def capacity(self):
        return self.choices.shape[0]

    def apply(self, state):
        if not self.edges:
            return state[None, :], jnp.asarray([2.0])
        if self.cutoff == 0:
            return state[None, :], jnp.asarray([0.0])
        shifts = (
            jnp.broadcast_to(1 - 2 * state[jnp.asarray(self.edges)], self.shifts.shape)
            if self.cutoff == 1
            else self.shifts
        )
        xp = jnp.broadcast_to(state, (self.capacity, state.shape[0]))
        spins = state[jnp.asarray(self.edges)] + shifts
        good = jnp.all((spins >= 0) & (spins <= self.cutoff), axis=-1)
        xp = xp.at[:, jnp.asarray(self.edges)].set(jnp.clip(spins, 0, self.cutoff))
        values = jnp.full((self.capacity,), float(self.sign))
        for v, (edge_sites, sites, channels, valid, table) in enumerate(
            zip(
                self.vertex_edges,
                self.channel_sites,
                self.channels,
                self.valid,
                self.tables,
                strict=True,
            )
        ):
            sector, index, ok = locate(
                state, edge_sites, sites, self.cutoff, channels, valid
            )
            target_spins = xp[:, jnp.asarray(edge_sites)]
            powers = jnp.asarray(
                [(self.cutoff + 1) ** i for i in range(len(edge_sites) - 1, -1, -1)],
                dtype=jnp.int32,
            )
            target_sector = target_spins @ powers
            selected = self.choices[:, v]
            target_channels = channels[target_sector, selected]
            xp = xp.at[:, jnp.asarray(sites, dtype=jnp.int32)].set(target_channels)
            # Branch order (-,-),(-,+),(+,-),(+,+).
            branch = (shifts[:, (v - 1) % len(self.edges)] > 0).astype(
                jnp.int32
            ) * 2 + (shifts[:, v] > 0).astype(jnp.int32)
            values *= table[sector, branch, index, selected]
            good &= ok & valid[target_sector, selected]
        return jnp.where(good[:, None], xp, state[None, :]), jnp.where(
            good, values, 0.0
        )

    def amplitudes(self, state):
        """Evaluate a row without materializing full target configurations."""
        shifts = (
            jnp.broadcast_to(1 - 2 * state[jnp.asarray(self.edges)], self.shifts.shape)
            if self.cutoff == 1
            else self.shifts
        )
        spins = state[jnp.asarray(self.edges)] + shifts
        good = jnp.all((spins >= 0) & (spins <= self.cutoff), axis=-1)
        spins = jnp.clip(spins, 0, self.cutoff)
        values = jnp.full((self.capacity,), float(self.sign))
        for v, (edges, sites, channels, valid, table) in enumerate(
            zip(
                self.vertex_edges,
                self.channel_sites,
                self.channels,
                self.valid,
                self.tables,
                strict=True,
            )
        ):
            sector, index, ok = locate(
                state, edges, sites, self.cutoff, channels, valid
            )
            powers = jnp.asarray(
                [(self.cutoff + 1) ** i for i in range(len(edges) - 1, -1, -1)],
                jnp.int32,
            )
            incoming, outgoing = self.incoming[v], self.outgoing[v]
            # Only the two incident loop edges change at this vertex.
            target = (
                sector
                + (spins[:, v - 1] - state[edges[incoming]]) * powers[incoming]
                + (spins[:, v] - state[edges[outgoing]]) * powers[outgoing]
            )
            selected = self.choices[:, v]
            branch = (shifts[:, v - 1] > 0).astype(jnp.int32) * 2 + (
                shifts[:, v] > 0
            ).astype(jnp.int32)
            values *= table[sector, branch, index, selected]
            good &= ok & valid[target, selected]
        return jnp.where(good, values, 0.0)

    def selected_targets(self, states, choices):
        """Reconstruct only selected entries of table-backed loop rows."""
        shifts = self.shifts[choices]
        if self.cutoff == 1:
            shifts = 1 - 2 * states[:, jnp.asarray(self.edges)]
        spins = jnp.clip(states[:, jnp.asarray(self.edges)] + shifts, 0, self.cutoff)
        targets = states.at[:, jnp.asarray(self.edges)].set(spins)
        for v, (edges, sites, channels) in enumerate(
            zip(self.vertex_edges, self.channel_sites, self.channels, strict=True)
        ):
            powers = jnp.asarray(
                [(self.cutoff + 1) ** i for i in range(len(edges) - 1, -1, -1)],
                jnp.int32,
            )
            sector = targets[:, jnp.asarray(edges)] @ powers
            labels = channels[sector, self.choices[choices, v]]
            targets = targets.at[:, jnp.asarray(sites, dtype=jnp.int32)].set(labels)
        return targets


def compile_loop(
    hilbert,
    edges,
    directions,
    vertices,
    budget,
    *,
    special_vertex=None,
    adjoint=False,
    volume=DEFAULT_VOLUME_EVALUATION,
):
    """Build the padded row layout from the local tables along an oriented loop.

    An ordinary vertex contributes two fundamental insertions. A specified
    base vertex includes its volume commutator. Every row uses the same
    ordering of edge-spin branches and target channel choices.
    """
    channels, valid, tables = [], [], []
    vedges, sites, incoming, outgoing, caps = [], [], [], [], []
    for pos, v in enumerate(vertices):
        _, local, local_sites, triples = vertex_data(
            hilbert, hilbert.layout.vertex_ids[v]
        )
        inc, out = local.index(edges[pos - 1]), local.index(edges[pos])
        _, _, ch, mask = sector_layout(hilbert.two_j_max, len(local), budget)
        table = vertex_table(
            hilbert.two_j_max,
            len(local),
            inc,
            out,
            budget,
            triples if v == special_vertex else None,
            volume if v == special_vertex else DEFAULT_VOLUME_EVALUATION,
        )
        if adjoint:
            table = adjoint_table(
                table, hilbert.two_j_max, len(local), inc, out, budget
            )
        channels.append(jnp.asarray(ch))
        valid.append(jnp.asarray(mask))
        tables.append(jnp.asarray(table))
        vedges.append(local)
        sites.append(local_sites)
        incoming.append(inc)
        outgoing.append(out)
        caps.append(mask.shape[1])
    # At doubled cutoff one, each input edge has just one admissible shift.
    # The kernel obtains its sign from the input spin when evaluating the row.
    n_branches = 1 if hilbert.two_j_max < 2 else 2 ** len(edges)
    count = n_branches * int(np.prod(caps, dtype=object))
    budget.check("padded loop connections", count, budget.max_connections)
    combinations = tuple(product(*[range(cap) for cap in caps]))
    branches = (
        ((0,) * len(edges),)
        if hilbert.two_j_max < 2
        else tuple(product((-1, 1), repeat=len(edges)))
    )
    choices = np.tile(
        np.asarray(combinations, dtype=np.int32).reshape(
            (len(combinations), len(vertices))
        ),
        (len(branches), 1),
    )
    shifts = np.repeat(
        np.asarray(branches, dtype=np.int32).reshape((len(branches), len(edges))),
        len(combinations),
        axis=0,
    )
    return LoopKernel(
        edges,
        tuple(vedges),
        tuple(sites),
        tuple(incoming),
        tuple(outgoing),
        hilbert.two_j_max,
        (-1) ** directions.count(-1),
        tuple(channels),
        tuple(valid),
        tuple(tables),
        jnp.asarray(shifts),
        jnp.asarray(choices),
        (
            jnp.asarray(edges, dtype=jnp.int32),
            tuple(jnp.asarray(local, dtype=jnp.int32) for local in vedges),
            tuple(jnp.asarray(local_sites, dtype=jnp.int32) for local_sites in sites),
        ),
    )
