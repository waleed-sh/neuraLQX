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

"""Rank structural vertex transitions from the compiled loop and coupling data.

For a fixed loop and edge-shift pattern, intertwiner choices at different
vertices are independent. Their counts multiply. The proposal evaluates
integer triangle rules and decodes sampled mixed-radix ranks. Its sampled
path never constructs all output configurations or evaluates a volume.
"""

from itertools import product
from math import prod

import jax.numpy as jnp

import jax
from neuralqx.operator.residual_proposal import OutputSupport
from neuralqx.operator.residual_proposal import uniform_ranks
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from ._runtime_holonomy import state_path
from ._runtime_holonomy import valid_path
from ._runtime_recoupling import path_basis
from ._runtime_recoupling import path_shape


class _Loop(Struct):
    """Index the structurally admissible edge shifts and channels of one loop."""

    edges: tuple = field(static=True)
    vertex_edges: tuple = field(static=True)
    sites: tuple = field(static=True)
    incoming: tuple = field(static=True)
    outgoing: tuple = field(static=True)
    special: int = field(static=True)
    cutoff: int = field(static=True)
    width: int = field(static=True)
    moves: tuple

    @classmethod
    def from_kernel(cls, k):
        return cls(
            k.edges,
            k.vertex_edges,
            k.channel_sites,
            k.incoming,
            k.outgoing,
            k.special,
            k.cutoff,
            k.capacity,
            k.channel_moves,
        )

    def describe(self, x):
        """Count targets per edge-shift pattern and retain per-vertex channel counts."""
        shifts = jnp.asarray(
            tuple(product((-1, 1), repeat=len(self.edges))), dtype=jnp.int32
        )
        branch = (jnp.roll(shifts, 1, axis=1) > 0).astype(jnp.int32) * 2 + (
            shifts > 0
        ).astype(jnp.int32)
        spin = x[:, jnp.array(self.edges)]
        s = spin[:, None, :] + shifts[None]
        count = jnp.all((s >= 0) & (s <= self.cutoff), axis=-1).astype(jnp.int32)
        choices = []
        local_shifts = jnp.asarray(
            ((-1, -1), (-1, 1), (1, -1), (1, 1)), dtype=jnp.int32
        )
        for v, (edges, sites, incoming, outgoing) in enumerate(
            zip(
                self.vertex_edges, self.sites, self.incoming, self.outgoing, strict=True
            )
        ):
            spins = x[:, jnp.array(edges)]
            target = jnp.broadcast_to(spins[:, None], (len(x), 4, len(edges)))
            target = (
                target.at[:, :, incoming]
                .add(local_shifts[:, 0])
                .at[:, :, outgoing]
                .add(local_shifts[:, 1])
            )
            target = jnp.clip(target, 0, self.cutoff)
            if v == self.special:
                paths, valid = jax.vmap(
                    jax.vmap(lambda sp: path_basis(sp, self.cutoff, 0))
                )(target)
                labels = paths[..., 1:-2]
            else:
                channels = (
                    x[:, jnp.asarray(sites, dtype=jnp.int32)][:, None, :]
                    + self.moves[v]
                )

                def channel_mask(spins, chs):
                    return jax.vmap(
                        lambda s: jax.vmap(lambda c: valid_path(s, state_path(s, c)))(
                            chs
                        )
                    )(spins)

                valid = jax.vmap(channel_mask)(target, channels)
                labels = jnp.broadcast_to(
                    channels[:, None], (*valid.shape, channels.shape[-1])
                )
            prefix = jnp.cumsum(valid, dtype=jnp.int32, axis=-1)
            count *= prefix[:, :, -1][:, branch[:, v]]
            choices.append((labels, prefix))
        return count, (shifts, branch, tuple(choices))

    def decode(self, x, pattern, remaining, data):
        """Decode a target rank, using each vertex's admissible channel count as a radix."""
        shifts, branches, choices = data
        batch = jnp.arange(len(x))[:, None]
        y = jnp.broadcast_to(x[:, None], (*pattern.shape, x.shape[-1]))
        y = y.at[:, :, jnp.array(self.edges)].add(shifts[pattern])
        for v, sites in enumerate(self.sites):
            if not sites:
                continue
            channels, prefix = choices[v]
            b = branches[pattern, v]
            cumulative = prefix[batch, b]
            radix = jnp.maximum(1, cumulative[..., -1])
            digit = remaining % radix
            remaining = remaining // radix
            index = jnp.minimum(
                jnp.sum(cumulative <= digit[..., None], axis=-1),
                cumulative.shape[-1] - 1,
            )
            y = y.at[:, :, jnp.asarray(sites)].set(channels[batch, b, index])
        return y


class SectorOutputSupport(OutputSupport):
    """Complete column cover for simple compiled loops on any supported graph."""

    loops: tuple

    @classmethod
    def from_kernels(cls, kernels):
        """Construct a cover from simple loops whose ranks fit in int32.

        Coincident sets of shifted edges require coalescing target labels.
        Repeated edges within a loop or larger ranks select the general proposal.
        """
        loops = tuple(_Loop.from_kernel(k) for k in kernels)
        if sum(loop.width for loop in loops) > 2**31 - 1:
            # The per-pattern products use int32, as do the native local kernels.
            return None
        edge_sets = [frozenset(loop.edges) for loop in loops]
        if any(
            len(s) != len(loop.edges) for s, loop in zip(edge_sets, loops, strict=True)
        ):
            # A repeated link need not follow the inverse of our simple-loop
            # decoder. Bind the general covering proposal in that case.
            return None
        if len(set(edge_sets)) != len(loops):
            # An arbitrary future regulator could change the same set of links
            # along distinct paths. Generic coalescing restores unique ranks.
            return _CoalescedSectorSupport(loops)
        return cls(loops)

    @property
    def capacity(self):
        return sum(loop.width for loop in self.loops)

    def workspace_width(self, probes):
        if probes is None:
            return self.capacity
        width = probes
        for loop in self.loops:
            width += 2 ** len(loop.edges)
            for i, edges in enumerate(loop.vertex_edges):
                choices = (
                    prod(path_shape(loop.cutoff, len(edges), 0))
                    if i == loop.special
                    else len(loop.moves[i])
                )
                width += 4 * choices
        return width

    def _decode(self, states, keys, probes):
        descriptors = [loop.describe(states) for loop in self.loops]
        counts = jnp.concatenate([d[0] for d in descriptors], axis=1)
        prefix = jnp.cumsum(counts, axis=1)
        ranks, weights = uniform_ranks(keys, prefix[:, -1], probes, self.capacity)
        # Binary search avoids allocating events x patterns for exhaustive sums.
        if probes is not None and probes <= 4 and prefix.shape[1] <= 64:
            pattern = jnp.sum(
                prefix[:, None, :] <= ranks[..., None], axis=-1, dtype=jnp.int32
            )
        else:
            pattern = jax.vmap(
                lambda p, r: jnp.searchsorted(p, r, side="right", method="scan")
            )(prefix, ranks)
        pattern = jnp.minimum(pattern, prefix.shape[1] - 1)
        start = jnp.take_along_axis(prefix - counts, pattern, axis=1)
        y = jnp.broadcast_to(states[:, None], (*ranks.shape, states.shape[-1]))
        offset = 0
        for loop, (n, data) in zip(self.loops, descriptors, strict=True):
            loc = pattern - offset
            value = loop.decode(
                states, jnp.clip(loc, 0, n.shape[1] - 1), ranks - start, data
            )
            y = jnp.where(((loc >= 0) & (loc < n.shape[1]))[..., None], value, y)
            offset += n.shape[1]
        return jnp.where(jnp.isfinite(weights)[..., None], y, states[:, None]), weights

    def draw(self, states, keys, probes):
        """Draw target ranks and reconstruct the selected spin and intertwiner labels."""
        return self._decode(states, keys, probes)

    def rows(self, states):
        """Return all structurally allowed spin network outputs with a padding mask."""
        y, w = self._decode(states, jnp.zeros((len(states), 2), jnp.uint32), None)
        return y, jnp.isfinite(w)


class _CoalescedSectorSupport(SectorOutputSupport):
    def workspace_width(self, probes):
        return self.capacity

    def draw(self, states, keys, probes):
        return OutputSupport.draw(self, states, keys, probes)
