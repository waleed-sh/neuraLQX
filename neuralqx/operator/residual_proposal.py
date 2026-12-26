# Copyright (c) 2026 The neuraLQX Authors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License").
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Auxiliary output proposals for positive residuals of discrete operators.

The returned log weights are -log(number of probes * q(y | x)), or zero for
each enumerated output. Invalid events carry -infinity and a valid filler
label. The proposal is independent of variational parameters.
"""

from functools import partial
from math import isfinite
from math import log
from math import prod

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.utils.errors import NeuralqxNotImplementedError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import field

from .connectivity import coalesce_connections


class ReciprocalSupport(Struct):
    """Certify that the numerical adjoint finds every nonzero physical matrix entry.

    Return this marker from `action.residual_output_support()` when
    `action[y, x] != 0` if and only if `action.adjoint[x, y] != 0` after
    summing duplicate entries in each row. This is automatic for a transpose
    view that shares its sparse coefficients with the forward action.

    FullResidual uses the adjoint row at a sampled ket to choose an output.
    If forward and adjoint kernels compute their coefficients independently,
    roundoff can leave one of the two entries exactly zero. In that case use
    a structural cover or allow FullResidual to select its defensive proposal.
    """


class OutputSupport(Struct):
    """Describe the outputs reachable from a ket for a discrete action.

    In the matrix convention `A[y, x]`, `x` is the input ket and `y` is the
    output. For each `x`, a cover must include every valid `y` with a
    nonzero coalesced coefficient. It may also include outputs with zero
    coefficient. FullResidual evaluates the physical matrix row at each
    selected output, so those extra candidates affect the cost and variance.

    Subclass this type and implement `capacity` and `rows`. The default
    `draw` samples uniformly from the distinct valid labels in each row.
    Override `draw` when a factorized proposal can generate an output
    without allocating the whole row. Store arrays as pytree leaves and
    keep the number of array slots fixed when tracing device code.
    """

    @property
    def capacity(self):
        """Maximum number of candidate slots per input, including duplicates and padding."""
        raise NeuralqxNotImplementedError(
            "An output cover must give its maximum number of slots."
        )

    def workspace_width(self, probes):
        """Return the number of candidate slots needed for one source.

        FullResidual uses this bound when choosing its preparation block size.
        The default constructs a whole row. A sampler that decodes individual
        output proposals can provide a smaller bound for a finite probe count.
        """
        return max(1, self.capacity)

    def rows(self, states):
        """Return padded target labels and a validity mask for each input ket.

        For `states` of shape `(batch, sites)`, return an array with shape
        `(batch, capacity, sites)` and a boolean mask of shape
        `(batch, capacity)`. True slots are admissible configurations of the
        target Hilbert space. Repeated labels are allowed.
        """
        raise NeuralqxNotImplementedError(
            "An output cover must supply its target labels and mask."
        )

    def draw(self, states, keys, probes):
        """Draw outputs and return their log inverse-probability weights.

        Supply one random key per input ket and a positive integer `probes`.
        The return shapes are `(batch, probes, sites)` and `(batch, probes)`.
        For a conditional probability `q(y | x)`, each occurrence carries
        `-log(probes * q(y | x))`. The probability must include every way the
        proposal can produce that label. Draws are taken with replacement.

        With `probes=None`, return every distinct valid output once with log
        weight zero. For empty rows and padding, return a valid filler label
        with log weight equal to negative infinity.
        """
        targets, valid = self.rows(states)
        targets = jnp.where(valid[..., None], targets, states[:, None])
        targets, counts = coalesce_connections(targets, valid.astype(jnp.int32))
        degrees = jnp.count_nonzero(counts, axis=1).astype(jnp.int32)
        ranks, weights = uniform_ranks(keys, degrees, probes, self.capacity)
        if targets.shape[1] == 0:
            return (
                jnp.broadcast_to(states[:, None], (*ranks.shape, states.shape[-1])),
                weights,
            )
        selected = jnp.take_along_axis(targets, ranks[..., None], axis=1)
        return (
            jnp.where(jnp.isfinite(weights)[..., None], selected, states[:, None]),
            weights,
        )


def uniform_ranks(keys, degrees, probes, capacity):
    """Choose zero-based ranks among the available outputs of each input.

    With a finite probe count an input of degree d contributes log(d/probes)
    per draw. Empty rows receive negative infinite weight. In exhaustive
    mode all ranks below the degree have unit weight and the remaining slots
    pad the row to its declared capacity.
    """
    if probes is None:
        ranks = jnp.broadcast_to(
            jnp.arange(max(1, capacity)), (len(keys), max(1, capacity))
        )
        return ranks, jnp.where(ranks < degrees[:, None], 0.0, -jnp.inf)
    ranks = jax.vmap(
        lambda k, d: jax.random.randint(k, (probes,), 0, jnp.maximum(1, d))
    )(keys, degrees)
    log_weight = jnp.log(jnp.maximum(1, degrees).astype(jnp.result_type(1.0))) - log(
        probes
    )
    return ranks, jnp.broadcast_to(
        jnp.where(degrees > 0, log_weight, -jnp.inf)[:, None], ranks.shape
    )


class NumericalColumns(OutputSupport):
    """Candidates from a certified transpose when composing structural rules."""

    reverse: object

    @property
    def capacity(self):
        return self.reverse.max_conn_size

    def rows(self, states):
        targets, mels = self.reverse.get_conn_padded(states, use_streaming=False)
        # Separate paths are an upper bound even when their sum cancels.
        return targets, mels != 0


class DiagonalSupport(OutputSupport):
    """Every input can propose itself, including at a numerical zero."""

    capacity = property(lambda self: 1)

    def rows(self, states):
        return states[:, None], jnp.ones((len(states), 1), bool)


class UnionSupport(OutputSupport):
    """The union of the output candidates of additive terms."""

    terms: tuple

    @property
    def capacity(self):
        return sum(t.capacity for t in self.terms)

    def rows(self, states):
        pairs = [t.rows(states) for t in self.terms]
        return tuple(
            jnp.concatenate(items, axis=1) for items in zip(*pairs, strict=True)
        )


class ProductSupport(OutputSupport):
    """Follow factors in ket-action order. Keep distinct physical destinations."""

    terms: tuple

    @property
    def capacity(self):
        return prod(t.capacity for t in self.terms)

    def rows(self, states):
        labels = states[:, None]
        valid = jnp.ones(labels.shape[:2], bool)
        for t in self.terms:
            nxt, ok = t.rows(labels.reshape(-1, states.shape[-1]))
            ok = ok.reshape(len(states), valid.shape[1], t.capacity) & valid[..., None]
            valid = ok.reshape(len(states), -1)
            labels = nxt.reshape(len(states), valid.shape[1], states.shape[-1])
            labels = jnp.where(valid[..., None], labels, states[:, None])
        return labels, valid


class EmbeddedSupport(OutputSupport):
    """Lift parent output proposals through a basis injection, retaining their probability."""

    parent: OutputSupport
    embedding: object

    @property
    def capacity(self):
        return self.parent.capacity

    def workspace_width(self, probes):
        return self.parent.workspace_width(probes)

    def rows(self, states):
        y, valid = self.parent.rows(self.embedding.embed(states))
        sources, inside = self.embedding.project(y)
        ok = valid & inside
        return jnp.where(ok[..., None], sources, states[:, None]), ok

    def draw(self, states, keys, probes):
        y, w = self.parent.draw(self.embedding.embed(states), keys, probes)
        sources, inside = self.embedding.project(y)
        ok = inside & jnp.isfinite(w)
        return jnp.where(ok[..., None], sources, states[:, None]), jnp.where(
            ok, w, -jnp.inf
        )


class SiteSupport(OutputSupport):
    """Propose a local change of basis labels on one of several sets of sites.

    Args:
        hilbert: Target discrete Hilbert space. Its local domains determine
            the possible replacement labels and its constraint checks validity.
        sites: Sequence of tuples of zero-based site indices. Each tuple
            lists sites that one term of the action can change together.
            An empty tuple represents the identity move.

    For example, `SiteSupport(h, ((0, 1), (2,)))` covers an action that can
    change the first two sites together or the third site alone. All other
    labels keep their input values. The sampler chooses one distinct tuple
    uniformly and draws uniformly from the local domains at its sites.
    If both tuples can produce an output, their probabilities are added.
    Invalid configurations contribute zero and consume one draw.

    A finite probe count needs only the selected configurations. Exhaustive
    mode constructs the Cartesian product for each tuple and coalesces
    overlapping outputs. Its memory cost can grow quickly with tuple size.
    """

    hilbert: object = field(static=True)
    sites: tuple = field(static=True)

    def __post_init__(self):
        clean = tuple(dict.fromkeys(tuple(sorted(set(g))) for g in self.sites))
        if not clean or any(s < 0 or s >= self.hilbert.size for g in clean for s in g):
            raise NeuralqxValueError("SiteSupport needs in-range replacement stencils.")
        object.__setattr__(self, "sites", clean)

    def workspace_width(self, probes):
        """Return the sampled width, or the full candidate capacity for an exhaustive sum."""
        return max(1, self.capacity if probes is None else probes)

    @property
    def sizes(self):
        """Number of local replacements per tuple before applying the Hilbert space constraint."""
        return tuple(prod(self.hilbert.local_sizes[s] for s in g) for g in self.sites)

    @property
    def capacity(self):
        """Sum of the Cartesian product sizes, before counting overlaps or invalid labels."""
        return sum(self.sizes)

    def rows(self, states):
        """Enumerate local Cartesian products and mark the configurations accepted by the Hilbert space."""
        original = self.hilbert.states_to_local_indices(states)
        blocks = []
        for g, size in zip(self.sites, self.sizes, strict=True):
            indices = jnp.broadcast_to(
                original[:, None], (len(states), size, states.shape[1])
            )
            if g:
                dims = tuple(self.hilbert.local_sizes[s] for s in g)
                digits = jnp.stack(
                    jnp.unravel_index(jnp.arange(size, dtype=jnp.int32), dims), axis=-1
                )
                indices = indices.at[:, :, jnp.array(g)].set(digits[None])
            blocks.append(
                self.hilbert.local_indices_to_states(indices, dtype=states.dtype)
            )
        labels = jnp.concatenate(blocks, axis=1)
        return labels, self.hilbert.is_valid(labels)

    def draw(self, states, keys, probes):
        """Draw site replacements and include every overlapping tuple in each output probability."""
        if probes is None:
            return super().draw(states, keys, probes)
        sizes = jnp.asarray(self.hilbert.local_sizes, dtype=jnp.int32)
        masks = np.zeros((len(self.sites), len(sizes)), bool)
        for row, g in enumerate(self.sites):
            masks[row, list(g)] = True
        masks = jnp.asarray(masks)
        original = self.hilbert.states_to_local_indices(states)

        def one(x, k):
            choice, refresh = jax.random.split(k)
            selected = jax.random.randint(choice, (probes,), 0, len(self.sites))
            digits = jax.random.randint(
                refresh, (probes, len(sizes)), 0, sizes, dtype=jnp.int32
            )
            return jnp.where(masks[selected], digits, x)

        idx = jax.vmap(one)(original, keys)
        y = self.hilbert.local_indices_to_states(idx, dtype=states.dtype)
        delta = idx != original[:, None]
        # Accumulate without building an events x stencils x sites tensor.
        logq = jnp.full(idx.shape[:2], -jnp.inf)
        for i, size in enumerate(self.sizes):
            covered = jnp.all(~delta | masks[i], axis=-1)
            logq = jnp.logaddexp(
                logq, jnp.where(covered, -log(len(self.sites)) - log(size), -jnp.inf)
            )
        valid = self.hilbert.is_valid(y)
        return jnp.where(valid[..., None], y, states[:, None]), jnp.where(
            valid, -logq - log(probes), -jnp.inf
        )


class DefensiveProposal(Struct):
    """Mix an adjoint-row proposal with independent draws from all local domains.

    Args:
        fraction: Probability of drawing from the product of uniform local
            distributions. The default is 1/16. Values must be greater than
            zero and at most one. A value of one uses only the product law.

    The other component draws uniformly from the distinct nonzero entries
    in the adjoint row at the source. An empty row or an unavailable adjoint
    uses the product law alone. Invalid product draws have zero payoff.
    The estimator weights each valid draw by the probability of the full
    mixture, including any contribution from the other component.

    This is the default for an operator without a known output cover. Every
    admissible configuration has positive proposal probability, although a
    product draw can have low acceptance on a strongly constrained space.
    A known local stencil can give more useful probes at the same cost.
    """

    fraction: float = field(static=True, default=1 / 16)

    def __post_init__(self):
        if not isfinite(self.fraction) or not 0 < self.fraction <= 1:
            raise NeuralqxValueError("The covering fraction must lie in (0, 1].")


class _BoundMixture(Struct):
    hilbert: object = field(static=True)
    reverse: object
    fraction: float = field(static=True)

    def workspace_width(self, probes):
        return max(
            probes, self.reverse.max_conn_size if self.reverse is not None else 0
        )

    def draw(self, states, keys, probes):
        sizes = jnp.asarray(self.hilbert.local_sizes, dtype=jnp.int32)
        log_uniform = -sum(log(d) for d in self.hilbert.local_sizes)
        if self.reverse is None or self.fraction == 1:
            digits = jax.vmap(
                lambda k: jax.random.randint(
                    k, (probes, len(sizes)), 0, sizes, dtype=jnp.int32
                )
            )(keys)
            ys = self.hilbert.local_indices_to_states(digits, dtype=states.dtype)
            ok = self.hilbert.is_valid(ys)
            return jnp.where(ok[..., None], ys, states[:, None]), jnp.where(
                ok, -log_uniform - log(probes), -jnp.inf
            )
        targets, m = coalesce_connections(
            *self.reverse.get_conn_padded(states, use_streaming=False)
        )
        if m.shape[1] == 0:
            return _BoundMixture(self.hilbert, None, 1.0).draw(states, keys, probes)
        degrees = jnp.count_nonzero(m, axis=1)
        frac = jnp.where(degrees == 0, 1.0, self.fraction)

        def probe(k):
            # One event per source in this pass. Peak membership storage is
            # batch x row width, independent of the requested probe count.
            def randoms(k, frac, d):
                choose, sparse, dense = jax.random.split(k, 3)
                return (
                    jax.random.bernoulli(choose, frac),
                    jax.random.randint(sparse, (), 0, jnp.maximum(d, 1)),
                    jax.random.randint(dense, sizes.shape, 0, sizes, dtype=jnp.int32),
                )

            broad, rank, digits = jax.vmap(randoms)(k, frac, degrees)
            sparse_y = targets[jnp.arange(len(states)), rank]

            def mix(_):
                broad_y = self.hilbert.local_indices_to_states(
                    digits, dtype=states.dtype
                )
                in_sparse = jnp.any(
                    (m != 0) & jnp.all(targets == broad_y[:, None], axis=-1), axis=1
                )
                return (
                    jnp.where(broad[:, None], broad_y, sparse_y),
                    (~broad) | in_sparse,
                    (~broad) | self.hilbert.is_valid(broad_y),
                )

            y, hit, ok = jax.lax.cond(
                jnp.any(broad),
                mix,
                lambda _: (sparse_y, degrees > 0, degrees > 0),
                None,
            )
            logq = jnp.logaddexp(
                jnp.log(frac) + log_uniform,
                jnp.where(
                    hit,
                    jnp.log1p(-frac)
                    - jnp.log(jnp.maximum(1, degrees).astype(jnp.result_type(1.0))),
                    -jnp.inf,
                ),
            )
            return jnp.where(ok[:, None], y, states), jnp.where(
                ok, -logq - log(probes), -jnp.inf
            )

        if probes == 1:
            y, w = probe(keys)
            return y[:, None], w[:, None]
        event_keys = jax.vmap(lambda k: jax.random.split(k, probes))(keys)
        y, w = jax.lax.map(probe, jnp.swapaxes(event_keys, 0, 1))
        return jnp.swapaxes(y, 0, 1), w.T


def composable(action):
    """Resolve a bounded structural cover when lifting a primitive into algebra."""
    proposal = action.residual_output_support()
    if isinstance(proposal, ReciprocalSupport):
        return NumericalColumns(action.adjoint)
    return proposal if isinstance(proposal, OutputSupport) else None


@partial(jax.jit, static_argnames=("probes", "part"))
def draw_outputs(proposal, embedding, states, key, offset, *, probes, part):
    """Draw auxiliary outputs for one block of already embedded source configurations.

    The global occurrence offset distinguishes repeated ket labels and makes
    the draws reproducible under a different sample partition. Output-region
    filtering sets rejected events to zero weight and keeps their original
    proposal law. The returned labels and log weights are flattened in
    source-major, probe-minor order.
    """
    keys = jax.vmap(lambda i: jax.random.fold_in(key, i + offset))(
        jnp.arange(len(states), dtype=jnp.uint32)
    )
    y, w = proposal.draw(states, keys, probes)
    if part != "all":
        _, inside = embedding.project(y)
        w = jnp.where(inside if part == "retained" else ~inside, w, -jnp.inf)
    y = jnp.where(jnp.isfinite(w)[..., None], y, states[:, None])
    return y.reshape(-1, states.shape[-1]), w.reshape(-1)


__all__ = ["DefensiveProposal", "OutputSupport", "ReciprocalSupport", "SiteSupport"]
