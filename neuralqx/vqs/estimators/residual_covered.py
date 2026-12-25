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

"""Device-local planning and evaluation for output proposals with coverage.

The physical action row supplies the entire coherent amplitude, its incoherent
squared norm and each occurrence's source coefficient. No numerical support
decision made by an independently evaluated adjoint enters that calculation.
"""

from functools import partial

import jax.numpy as jnp

import jax
from neuralqx.jax.streaming import apply_batched
from neuralqx.jax.streaming import apply_connected
from neuralqx.operator.connectivity import coalesce_connections
from neuralqx.operator.residual_proposal import draw_outputs

from . import residual as common
from .connectivity import _capacity


def _log_abs(coef):
    return jnp.log(jnp.where(coef != 0, jnp.abs(coef), 1.0))


def _event_weights(coef, log_inverse):
    return jnp.where(
        (coef != 0) & ~jnp.isneginf(log_inverse),
        2 * _log_abs(coef) + log_inverse,
        -jnp.inf,
    )


@partial(jax.jit, static_argnames=("direct", "ranges"))
def _lookup(states, mels, owners, queries, row_ids, *, direct, ranges):
    """Match every source occurrence back to its own coalesced physical entry.

    With one event per row this is a segmented reduction. Shared output rows
    use one exact sort/merge on (row, label), sized by entries + events.
    No array has shape (events, entries).
    """
    if not len(mels):
        return jnp.zeros(len(queries), mels.dtype)
    if direct:
        matched = jnp.all(states == queries[owners], axis=-1)
        return jax.ops.segment_sum(jnp.where(matched, mels, 0), owners, len(queries))
    labels = common._sort_keys(jnp.concatenate((states, queries)), ranges)
    rows = jnp.concatenate((owners, row_ids))
    n = len(mels)
    query = jnp.arange(len(rows)) >= n
    order = jnp.lexsort(
        (query, *(labels[:, i] for i in reversed(range(labels.shape[1]))), rows)
    )
    active = (order < n) & (mels[jnp.minimum(order, n - 1)] != 0)
    last = jax.lax.associative_scan(
        jnp.maximum, jnp.where(active, jnp.arange(len(order)), -1)
    )
    # Invert the permutation only for the event suffix.
    pos = jnp.zeros_like(order).at[order].set(last, unique_indices=True)[n:]
    entry = order[jnp.maximum(pos, 0)]
    hit = (
        (pos >= 0)
        & (rows[entry] == row_ids)
        & jnp.all(labels[entry] == labels[n:], axis=-1)
    )
    return jnp.where(hit, mels[jnp.minimum(entry, n - 1)], 0)


def _ranges(hilbert):
    from neuralqx.hilbert.local import LocalRange

    spaces = getattr(hilbert, "local_spaces", ())
    if len(spaces) == hilbert.size and all(isinstance(s, LocalRange) for s in spaces):
        return tuple((s.start, s.step, s.local_size) for s in spaces)
    return None


def _project_physical(embedding, labels, mels, filler):
    """Zero slots may contain arbitrary labels. Custom decoders receive valid input."""
    if embedding.encode is None and embedding.source == embedding.target:
        # A nonzero public operator connection is a physical target state.
        return labels, mels
    safe = jnp.where((mels != 0)[..., None], labels, embedding.embed(filler))
    projected, inside = embedding.project(safe)
    return projected, jnp.where(inside, mels, 0)


@partial(jax.jit, static_argnames=("ranges",))
def _index_physical(embedding, bases, targets, mels, owners, *, ranges):
    """Sort once by network input after coalescing complete physical rows.

    An injective embedding cannot merge two surviving entries of the same
    row. Extract the diagonal and assign global input IDs directly. Only the
    two final buffer lengths are needed on the host for capacity bucketing.
    """
    columns, mels = _project_physical(embedding, targets, mels, bases[owners])
    diagonal = jnp.all(columns == bases[owners], axis=1)
    diag = jax.ops.segment_sum(jnp.where(diagonal, mels, 0), owners, len(bases))
    active = (mels != 0) & ~diagonal
    labels = jnp.where(active[:, None], columns, bases[0])
    keys = common._sort_keys(labels, ranges)
    order = jnp.lexsort(
        (*(keys[:, i] for i in reversed(range(keys.shape[1]))), ~active)
    )
    keys = keys[order]
    live = active[order]
    starts = live & jnp.concatenate(
        (jnp.ones(1, bool), jnp.any(keys[1:] != keys[:-1], axis=1))
    )
    ids = jnp.where(live, jnp.cumsum(starts, dtype=jnp.int32) - 1, 0)
    first = jnp.nonzero(starts, size=len(order), fill_value=0)[0]
    sizes = jnp.stack(
        (jnp.sum(live, dtype=jnp.int32), jnp.sum(starts, dtype=jnp.int32))
    )
    return (
        labels[order[first]],
        jnp.where(live, mels[order], 0),
        owners[order],
        ids,
        diag,
        sizes,
    )


def compact_plan(spec, samples, key, offset, count):
    """Build a bounded compact row plan for a batch of source occurrences. Repeated outputs share their physical row. Each occurrence keeps its own source coefficient and inverse draw probability."""
    encoded = spec.embedding.embed(samples)
    width = encoded.shape[1] * encoded.dtype.itemsize + 12
    slots = spec.resolved_output_proposal.workspace_width(spec.n_probes)
    available = max(1, (32 * 1024**2) // max(1, slots * width))
    chunk = min(spec.connection_chunk_size or 128, 1 << (available.bit_length() - 1))
    outputs, logs = [], []
    for start in range(0, len(samples), chunk):
        x = encoded[start : start + chunk]
        # Fixed last-block shapes across repeated calls.
        width = min(chunk, len(samples))
        padded = jnp.pad(x, ((0, width - len(x)), (0, 0)), mode="edge")
        y, w = draw_outputs(
            spec.resolved_output_proposal,
            spec.embedding,
            padded,
            key,
            offset + start,
            probes=spec.n_probes,
            part=spec.part,
        )
        outputs.append(y[: len(x) * count])
        logs.append(w[: len(x) * count])
    all_y, jlog = jnp.concatenate(outputs), jnp.concatenate(logs)
    y, row_ids, first = common._unique_rows(all_y)
    base_ids = first // count
    bases = samples[base_ids]
    width = (
        spec.operator.hilbert.size * encoded.dtype.itemsize
        + jnp.dtype(spec.operator.dtype).itemsize
        + 4
    )
    limit = max(1, (64 * 1024**2) // max(1, spec.operator.max_conn_size * width))
    platform = next(iter(samples.devices())).platform
    requested = (
        spec.connection_chunk_size * count
        if spec.connection_chunk_size
        else (512 if platform == "cpu" else 128 * count)
    )
    cap = min(requested, 1 << (limit.bit_length() - 1))
    xp, coef, owners = common._blocked_rows(spec.operator, y, cap)
    # Match in target coordinates before projecting, including any component
    # later extracted as the representative-source diagonal.
    queries = jnp.repeat(encoded, count, axis=0)
    own = _lookup(
        xp,
        coef,
        owners,
        queries,
        row_ids,
        direct=len(y) == len(queries),
        ranges=_ranges(spec.operator.hilbert),
    )
    jlog = _event_weights(own, jlog)
    labels, coeff, owners, ids, diag, sizes = _index_physical(
        spec.embedding, bases, xp, coef, owners, ranges=_ranges(spec.hilbert)
    )
    entries, unique = (
        min(len(coeff), _capacity(int(n))) if n else 0 for n in jax.device_get(sizes)
    )
    return (
        labels[:unique],
        coeff[:entries],
        owners[:entries],
        ids[:entries],
        diag,
        jlog,
        base_ids,
        row_ids,
    )


@partial(jax.jit, static_argnames=("count", "chunk"))
def native_plan(spec, samples, key, offset, *, count, chunk):
    """Fused fixed-size preparation for tracing, accelerators and padded actions."""
    n = len(samples)
    blocks = (n + chunk - 1) // chunk
    padded = jnp.pad(samples, ((0, blocks * chunk - n), (0, 0)), mode="edge")

    def block(item):
        i, x = item
        encoded = spec.embedding.embed(x)
        ys, inv = draw_outputs(
            spec.resolved_output_proposal,
            spec.embedding,
            encoded,
            key,
            offset + i * chunk,
            probes=spec.n_probes,
            part=spec.part,
        )
        targets, c = coalesce_connections(
            *spec.operator.get_conn_padded(ys, use_streaming=False)
        )
        origins = jnp.repeat(encoded, count, axis=0)
        own = jnp.sum(
            jnp.where(jnp.all(targets == origins[:, None], axis=-1), c, 0), axis=-1
        )
        logw = _event_weights(own, inv)
        xbar = jnp.repeat(x, count, axis=0)
        projected, c = _project_physical(spec.embedding, targets, c, xbar[:, None])
        c = jnp.where((~jnp.isneginf(logw))[:, None], c, 0)
        return (jnp.where((c != 0)[..., None], projected, xbar[:, None]), c, logw)

    xp, c, w = jax.lax.map(
        block, (jnp.arange(blocks), padded.reshape(blocks, chunk, samples.shape[-1]))
    )
    size = n * count
    width = c.shape[-1]
    c = c.reshape(-1, width)[:size] if width else jnp.empty((size, 0), c.dtype)
    xp = xp.reshape(blocks * chunk * count, width, samples.shape[-1])[:size]
    owners = jnp.repeat(jnp.arange(size, dtype=jnp.int32), width)
    return (
        xp.reshape(size * width, samples.shape[-1]),
        c.reshape(-1),
        owners,
        jnp.arange(size * width, dtype=jnp.int32),
        jnp.zeros(size, c.dtype),
        w.reshape(-1)[:size],
        jnp.arange(size, dtype=jnp.int32) // count,
        jnp.arange(size, dtype=jnp.int32),
    )


def local_plan(spec, samples, key, offset):
    """Choose compact or fixed-width physical rows for one local sample shard and return the plan arrays and number of output slots per source."""
    count = (
        spec.n_probes
        if spec.n_probes is not None
        else max(1, spec.resolved_output_proposal.capacity)
    )
    if (
        not isinstance(samples, jax.core.Tracer)
        and len(samples.devices()) == 1
        and hasattr(spec.operator, "get_conn_compact")
    ):
        return compact_plan(spec, samples, key, offset, count), count
    # Bound simultaneous labels by physical row width and the number of probes.
    # A single exhaustive origin remains the unavoidable lower bound.
    width = (
        spec.operator.hilbert.size * samples.dtype.itemsize
        + jnp.dtype(spec.operator.dtype).itemsize
        + 4
    )
    row_bytes = (
        max(
            count * max(1, spec.operator.max_conn_size),
            spec.resolved_output_proposal.workspace_width(spec.n_probes),
        )
        * width
    )
    space = max(1, (32 * 1024**2) // max(1, row_bytes))
    chunk = min(
        len(samples), spec.connection_chunk_size or 128, 1 << (space.bit_length() - 1)
    )
    return native_plan(spec, samples, key, offset, count=count, chunk=chunk), count


@partial(
    jax.jit,
    static_argnames=("apply", "n_outputs", "chunk_size", "axis_name", "dense_rows"),
)
def values(
    apply,
    variables,
    samples,
    arrays,
    density,
    *,
    n_outputs,
    chunk_size,
    axis_name=None,
    dense_rows=False,
):
    """Share each row norm in proportion to |A[y,x] psi(x)| squared.

    Scale the complex terms before summation. A common per-row log scale
    cancels between coherent and incoherent squares. Combine source and
    proposal weights in log space before exponentiation, including at nodes.
    """
    states, mels, owners, ids, diag, factors, base_ids, output_ids = arrays
    logs = apply_batched(apply, variables, samples, chunk_size=chunk_size)
    base = logs[base_ids]
    nr = len(base)
    on = mels != 0
    d_on = diag != 0
    d_abs = jnp.where(d_on, abs(diag), 1.0)
    d_log = base + jnp.log(d_abs)
    scale = jnp.where(d_on, d_log.real, -jnp.inf)
    if len(mels):
        own = (
            base_ids[owners]
            if dense_rows
            else jax.ops.segment_min(
                jnp.where(on, base_ids[owners], len(samples)), ids, len(states)
            )
        )
        target = apply_connected(
            apply,
            variables,
            samples,
            states,
            jnp.minimum(own, len(samples) - 1),
            chunk_size=chunk_size,
        )
        a_abs = jnp.where(on, abs(mels), 1.0)
        a_log = (target if dense_rows else target[ids]) + jnp.log(a_abs)
        candidates = jnp.where(on, a_log.real, -jnp.inf)
        maximum = (
            jnp.max(candidates.reshape(nr, -1), axis=1)
            if dense_rows
            else jax.ops.segment_max(candidates, owners, nr)
        )
        scale = jnp.maximum(scale, maximum)
    scale = jax.lax.stop_gradient(jnp.where(jnp.isfinite(scale), scale, 0.0))

    def terms(coef, mag, log_term, shift, active):
        # Componentwise division also handles representable subnormal-scale
        # complex coefficients without forming their squared magnitudes.
        unit = coef.real / mag
        if jnp.issubdtype(coef.dtype, jnp.complexfloating):
            unit = jax.lax.complex(unit, coef.imag / mag)
        return unit * jnp.exp(jnp.where(active, log_term - shift, 0.0))

    def norm2(x):
        return x.real * x.real + x.imag * x.imag

    acted = terms(diag, d_abs, d_log, scale, d_on)
    mass = norm2(acted)
    if len(mels):
        pieces = terms(mels, a_abs, a_log, scale[owners], on)
        if dense_rows:
            block = pieces.reshape(nr, -1)
            acted += jnp.sum(block, axis=1)
            mass += jnp.sum(norm2(block), axis=1)
        else:
            acted += jax.ops.segment_sum(pieces, owners, nr)
            mass += jax.ops.segment_sum(norm2(pieces), owners, nr)
    ratio = norm2(acted) / jnp.where(mass > 0, mass, 1.0)
    logw = jnp.where(jnp.isneginf(logs.real), -jnp.inf, 2 * logs.real - density)
    shift = jax.lax.stop_gradient(jnp.max(logw))
    if axis_name is not None:
        shift = jax.lax.pmax(shift, axis_name)
    logw = logw - jnp.where(jnp.isfinite(shift), shift, 0.0)
    factors = factors.astype(jnp.result_type(logs.real, mels.real, density))
    r = ratio[output_ids]
    active = (r > 0) & jnp.isfinite(factors)
    log_event = (
        factors + jnp.repeat(logw, n_outputs) + jnp.log(jnp.where(active, r, 1.0))
    )
    local = jnp.exp(jnp.where(active, log_event, -jnp.inf))
    failed = (
        ~jnp.isfinite(r) | jnp.isnan(factors) | jnp.isposinf(factors)
    ) & ~jnp.isneginf(factors)
    local = jnp.where(failed, jnp.nan, local)
    return jnp.sum(local.reshape(len(samples), n_outputs), axis=1), jnp.exp(logw)


@partial(
    jax.jit, static_argnames=("apply", "merge", "n_outputs", "chunk_size", "dense_rows")
)
def single_device_gradient(
    apply,
    merge,
    parameters,
    model_state,
    samples,
    arrays,
    density,
    *,
    n_outputs,
    chunk_size,
    dense_rows,
):
    """Fuse the self-normalized objective and its pullback for one device.

    The connectivity plan consists of runtime operands. Compilation is reused
    across draws, parameter updates, and operators with identical plan shapes.
    """
    from neuralqx.jax.differentiation.real import split_tree_to_real

    coords, reassemble = split_tree_to_real(parameters)

    def loss(c):
        variables = merge(reassemble(c), model_state)
        numerator, denominator = values(
            apply,
            variables,
            samples,
            arrays,
            density,
            n_outputs=n_outputs,
            chunk_size=chunk_size,
            dense_rows=dense_rows,
        )
        return numerator.sum() / denominator.sum(), (numerator, denominator)

    (_, pair), grad = jax.value_and_grad(loss, has_aux=True)(coords)
    return *pair, reassemble(grad)
