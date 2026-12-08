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


"""Assemble sector-local vertex factors into padded and compact loop rows."""

from functools import partial
from itertools import product
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from .._cache import cached_map
from .batching import _take_rows
from .hamiltonian import _hamiltonian_labels
from .hamiltonian import batch_hamiltonian_branches
from .hamiltonian import hamiltonian_branches
from .inputs import local_inputs
from .inputs import state_path
from .inputs import valid_path
from .volume import _volume_matrix_bank
from .wilson import batch_ordinary_branches
from .wilson import ordinary_branches


class SectorLoopKernel(Struct):
    """Assemble a loop row from four local spin-shift branches at each vertex.

    Branch and channel indices select one factor per vertex. Their product
    gives the matrix element, and the same indices recover the target spin
    network. A nonnegative `special` identifies the volume insertion in a
    constraint loop. Wilson loops use ordinary holonomy factors throughout.
    """

    edges: tuple = field(static=True)
    vertex_edges: tuple = field(static=True)
    channel_sites: tuple = field(static=True)
    incoming: tuple = field(static=True)
    outgoing: tuple = field(static=True)
    cutoff: int = field(static=True)
    sign: int = field(static=True)
    special: int = field(static=True)
    triples: tuple = field(static=True)
    volume: Any = field(static=True)
    adjoint: bool = field(static=True)
    channel_moves: tuple
    logs: Any
    choices: Any
    shifts: Any

    @property
    def capacity(self):
        return self.choices.shape[0]

    def apply(self, state, columns=()):
        input_valid = jnp.asarray(True)
        labels, factors, masks = [], [], []
        for v, (edges, sites, inc, out) in enumerate(
            zip(
                self.vertex_edges,
                self.channel_sites,
                self.incoming,
                self.outgoing,
                strict=True,
            )
        ):
            spins = state[jnp.asarray(edges)]
            local_channels = state[jnp.asarray(sites, dtype=jnp.int32)]
            fixed = state_path(spins, local_channels)
            input_valid &= valid_path(spins, fixed)
            changes = jnp.asarray(tuple(product((-1, 1), repeat=2)), dtype=jnp.int32)
            if v == self.special:
                basis, mels, valid = hamiltonian_branches(
                    spins,
                    fixed,
                    changes,
                    self.logs,
                    columns,
                    incoming=inc,
                    outgoing=out,
                    cutoff=self.cutoff,
                    triples=jnp.asarray(self.triples, dtype=jnp.int32),
                    volume=self.volume,
                    adjoint=self.adjoint,
                )
                channels = basis[..., 1:-2]
            else:
                # Each local factor depends on only two spin shifts and this
                # vertex's channel choice. Contract it once for each distinct
                # combination, then gather over the complete loop product.
                # Evaluating it for every padded connection duplicates the
                # expensive reduced tensor contraction many times on K5.
                channels = local_channels + self.channel_moves[v]
                target_spins = jnp.broadcast_to(spins, (4, len(edges)))
                target_spins = target_spins.at[:, inc].add(changes[:, 0])
                target_spins = target_spins.at[:, out].add(changes[:, 1])
                target_spins = jnp.clip(target_spins, 0, self.cutoff)

                mels, valid = ordinary_branches(
                    spins,
                    fixed,
                    target_spins,
                    channels,
                    self.logs,
                    incoming=inc,
                    outgoing=out,
                    adjoint=self.adjoint,
                )
            labels.append(channels)
            factors.append(mels)
            masks.append(valid)
        return self._assemble(
            state, tuple(labels), tuple(factors), tuple(masks), input_valid
        )

    def apply_batch(self, states, columns=(), vertex_values=()):
        labels, factors, masks, valid = self._factors_batch(
            states, columns, vertex_values
        )
        return jax.vmap(self._assemble)(states, labels, factors, masks, valid)

    def _factors_batch(self, states, columns=(), vertex_values=()):
        input_valid = jnp.ones((len(states),), dtype=bool)
        labels, factors, masks = [], [], []
        for v, (edges, sites, inc, out) in enumerate(
            zip(
                self.vertex_edges,
                self.channel_sites,
                self.incoming,
                self.outgoing,
                strict=True,
            )
        ):
            keys, local_channels, valid_input = local_inputs(
                states, edges=edges, sites=sites
            )
            input_valid &= valid_input
            if v == self.special and len(vertex_values):
                channels, valid = _hamiltonian_labels(
                    keys[:, : len(edges)],
                    incoming=inc,
                    outgoing=out,
                    cutoff=self.cutoff,
                )
                mels = vertex_values
            elif v == self.special:

                def evaluate(keys, indices, edges=edges, inc=inc, out=out):
                    bank = (
                        ()
                        if self.adjoint
                        else _volume_matrix_bank(
                            keys[:, : len(edges)],
                            self.logs,
                            cutoff=self.cutoff,
                            triples=self.triples,
                            volume=self.volume,
                            incoming=inc,
                            outgoing=out,
                        )
                    )
                    return batch_hamiltonian_branches(
                        keys[:, : len(edges)],
                        keys[:, len(edges) :],
                        self.logs,
                        _take_rows(columns, indices),
                        bank,
                        incoming=inc,
                        outgoing=out,
                        cutoff=self.cutoff,
                        triples=jnp.asarray(self.triples, dtype=jnp.int32),
                        volume=self.volume,
                        adjoint=self.adjoint,
                    )

                basis, mels, valid = cached_map(
                    keys,
                    evaluate,
                    token=(
                        "hamiltonian",
                        len(edges),
                        inc,
                        out,
                        self.cutoff,
                        self.triples,
                        self.volume,
                        self.adjoint,
                        len(self.logs),
                    ),
                )
                channels = basis[..., 1:-2]
            else:
                channels = local_channels[:, None, :] + self.channel_moves[v]

                def evaluate(keys, _, edges=edges, inc=inc, out=out, v=v):
                    return batch_ordinary_branches(
                        keys[:, : len(edges)],
                        keys[:, len(edges) :],
                        self.channel_moves[v],
                        self.logs,
                        incoming=inc,
                        outgoing=out,
                        cutoff=self.cutoff,
                        adjoint=self.adjoint,
                    )

                # These small fundamental factors are cheaper to recalculate
                # than to keep as Python cache entries alongside volume blocks.
                mels, valid = evaluate(keys, None)
            labels.append(channels)
            factors.append(mels)
            masks.append(valid)
        return tuple(labels), tuple(factors), tuple(masks), input_valid

    def compact(self, states, columns=(), vertex_values=()):
        """Materialize full configurations only for nonzero local products."""
        labels, factors, masks, valid = self._factors_batch(
            states, columns, vertex_values
        )
        values, count_value = self._amplitudes(states, factors, masks, valid)
        count = int(count_value)
        capacity = 1 << (max(count, 1) - 1).bit_length()
        xp, mels, owners = self._pack(
            states, labels, values, count_value, capacity=capacity
        )
        return xp, mels, owners, count

    @jax.jit
    def cached_amplitudes(self, states, vertex_values):
        # The expensive vertex tensors are already cached. Fuse the remaining
        # local gathers, fundamental factors, masks and products in one launch.
        labels, factors, masks, valid = self._factors_batch(states, (), vertex_values)
        values, count = self._amplitudes(states, factors, masks, valid)
        return labels, values, count

    @partial(jax.jit, static_argnames=("capacity",))
    def _pack(self, states, labels, values, count, *, capacity):
        indices = jnp.nonzero(values.reshape(-1) != 0, size=capacity, fill_value=0)[0]
        owners, slots = indices // self.capacity, indices % self.capacity
        xp = self._states_at(states, labels, owners, slots)
        active = jnp.arange(capacity) < count
        xp = jnp.where(active[:, None], xp, states[owners])
        mels = jnp.where(active, values.reshape(-1)[indices], 0)
        return xp, mels, owners

    @jax.jit
    def _amplitudes(self, states, factors, masks, input_valid):
        edges = states[:, None, jnp.asarray(self.edges)] + self.shifts[None, :, :]
        valid = input_valid[:, None] & jnp.all(
            (edges >= 0) & (edges <= self.cutoff), axis=-1
        )
        values = jnp.full(valid.shape, float(self.sign))
        for v in range(len(self.channel_sites)):
            branch = (self.shifts[:, v - 1] > 0).astype(jnp.int32) * 2 + (
                self.shifts[:, v] > 0
            ).astype(jnp.int32)
            selected = self.choices[:, v]
            values *= factors[v][:, branch, selected]
            valid &= masks[v][:, branch, selected]
        values = jnp.where(valid, values, 0.0)
        return values, jnp.count_nonzero(values)

    @jax.jit
    def _states_at(self, states, labels, owners, slots):
        xp = states[owners]
        shifts = self.shifts[slots]
        xp = xp.at[:, jnp.asarray(self.edges)].add(shifts)
        for v, sites in enumerate(self.channel_sites):
            branch = (shifts[:, v - 1] > 0).astype(jnp.int32) * 2 + (
                shifts[:, v] > 0
            ).astype(jnp.int32)
            selected = self.choices[slots, v]
            channels = (
                labels[v][owners, branch, selected]
                if v == self.special
                else labels[v][owners, selected]
            )
            xp = xp.at[:, jnp.asarray(sites, dtype=jnp.int32)].set(channels)
        return xp

    @jax.jit
    def _assemble(self, state, labels, factors, masks, input_valid):
        # Fuse inexpensive gathers/scatters separately from local recoupling.
        # Eager scatter chains otherwise copy the large sample/connection/state
        # tensor repeatedly. This small graph-specific kernel compiles cheaply;
        # the expensive recoupling executables remain shared across vertices.
        xp = jnp.broadcast_to(state, (self.capacity, state.shape[0]))
        edge_spins = state[jnp.asarray(self.edges)] + self.shifts
        good = input_valid & jnp.all(
            (edge_spins >= 0) & (edge_spins <= self.cutoff), axis=-1
        )
        xp = xp.at[:, jnp.asarray(self.edges)].set(jnp.clip(edge_spins, 0, self.cutoff))
        values = jnp.full((self.capacity,), float(self.sign))
        for v, sites in enumerate(self.channel_sites):
            branch = (self.shifts[:, v - 1] > 0).astype(jnp.int32) * 2 + (
                self.shifts[:, v] > 0
            ).astype(jnp.int32)
            selected = self.choices[:, v]
            channels = (
                labels[v][branch, selected]
                if v == self.special
                else labels[v][selected]
            )
            xp = xp.at[:, jnp.asarray(sites, dtype=jnp.int32)].set(channels)
            values *= factors[v][branch, selected]
            good &= masks[v][branch, selected]
        return jnp.where(good[:, None], xp, state[None, :]), jnp.where(
            good, values, 0.0
        )
