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


"""Device-local evaluation of rectangular batches of operator connections."""

from __future__ import annotations

from math import isqrt
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.jax.shard_map import varying_over
from neuralqx.utils.errors import NeuralqxValueError

from .evaluation import apply_connected


def _axes(x):
    abstract = jax.typeof(x)
    return abstract.mat.varying if hasattr(abstract, "mat") else abstract.vma


def _vary_like(value, axes):
    # A model or a zero-filled tile can be constant on a manual work axis.
    # Both arms of data-dependent control flow need identical manual types.
    missing = tuple(axes - _axes(value))
    return varying_over(value, missing) if missing else value


def _partition(active, capacity):
    """Rank slots stably and return the first `capacity` inverse indices."""
    n = active.size
    dtype = jnp.int32 if max(n, capacity) <= jnp.iinfo(jnp.int32).max else jnp.int64
    slot = jnp.arange(n, dtype=dtype)
    prefix = jnp.cumsum(active, dtype=dtype)
    # Live entries count upwards from zero. Holes count downwards from n-1.
    # This is a permutation even for all-zero rows, so no two writes collide
    # and the reverse gather also has a well-defined, unique destination.
    rank = jnp.where(active, prefix - 1, (n - 1 - slot) + prefix)
    order = (
        jnp.zeros(capacity, dtype).at[rank].set(slot, mode="drop", unique_indices=True)
    )
    return order, rank


def _padding_matches(samples, targets, active, count, bound, axes):
    """Prove that every inactive slot already contains its own source."""
    rows = len(samples)
    width = active.shape[-1]
    grouped = active.size // width
    flat = targets.reshape((active.size, samples.shape[-1]))
    missing = active.size - count

    def compact_check():
        holes, _ = _partition(~active.reshape(-1), bound)
        ids = (holes // width) % rows
        equal = jnp.all(flat[holes] == samples[ids], axis=-1)
        unused = jnp.arange(bound, dtype=holes.dtype) >= missing
        return _vary_like(jnp.all(unused | equal), axes)

    if grouped >= bound:
        return compact_check()

    # A row reduction can provide a smaller, scatter-free set of witnesses.
    # Its cardinality equals the total number of holes iff no row has a
    # second hole. Otherwise fall back to the exact, unrestricted check.
    columns = jnp.arange(width, dtype=count.dtype)
    last = jnp.max(jnp.where(active, -1, columns), axis=-1).reshape(-1)
    covered = jnp.sum(last >= 0, dtype=count.dtype) == missing

    def row_check():
        row = jnp.arange(grouped, dtype=count.dtype)
        positions = row * width + jnp.maximum(last, 0)
        equal = jnp.all(flat[positions] == samples[row % rows], axis=-1)
        return _vary_like(jnp.all((last < 0) | equal), axes)

    return jax.lax.cond(covered, row_check, compact_check)


def _map_live_tiles(evaluate, tiles, count, axes):
    """Run full groups and a bounded tail with two static scan bodies."""
    n, tile = tiles.shape
    group = isqrt(n)
    groups = n // group
    steps = (count - 1) // tile + 1
    complete = steps // group
    output = jax.eval_shape(evaluate, jax.ShapeDtypeStruct((tile,), tiles.dtype))

    def guarded_map(blocks, limit, run, shape):
        def step(args):
            index, block = args
            return jax.lax.cond(
                index < limit,
                lambda: _vary_like(run(block), axes),
                lambda: _vary_like(jnp.zeros(shape, output.dtype), axes),
            )

        return jax.lax.map(
            jax.checkpoint(step), (jnp.arange(len(blocks), dtype=tiles.dtype), blocks)
        )

    if group == 1:
        return guarded_map(tiles, steps, evaluate, (tile,))

    # A conditional can entail a device synchronization on a GPU. Test a
    # whole group at once and run its fixed-length inner scan unconditionally.
    # This bounds the number of decisions by groups + group - 1, with only
    # two model bodies regardless of the number of tiles or their density.
    blocks = tiles[: groups * group].reshape(groups, group, tile)
    bulk = guarded_map(
        blocks, complete, lambda block: jax.lax.map(evaluate, block), (group, tile)
    ).reshape(-1, tile)

    # The remainder begins at the first unfilled group, which is data
    # dependent. Extra index and scalar slots avoid dynamic-slice clamping
    # for the last group, without ever padding a configuration tensor.
    start = complete * group
    tail = group - 1
    tiles = jnp.pad(tiles, ((0, len(bulk) + tail - n), (0, 0)))
    last = jax.lax.dynamic_slice_in_dim(tiles, start, tail)
    partial = guarded_map(last, steps - start, evaluate, (tile,))
    logs = jnp.pad(bulk, ((0, tail), (0, 0)))
    return jax.lax.dynamic_update_slice_in_dim(logs, partial, start, axis=0)[:n]


def _packed_logs(
    apply, variables, samples, targets, active, count, tile, axes, *, limit=None
):
    """Evaluate live tiles, then undo the permutation on scalar amplitudes."""
    width = active.shape[-1]
    chunks = (active.size + tile - 1) // tile
    order, rank = _partition(active.reshape(-1), chunks * tile)
    flat = targets.reshape((-1, samples.shape[-1]))
    dtype = jnp.result_type(targets, samples)

    @jax.checkpoint
    def model(x, rows):
        return apply_connected(
            apply, variables, samples, x, rows, chunk_size=tile
        ).reshape((tile,))

    def evaluate(indices):
        # Checkpoint after gathering so a transposed group retains only its
        # own inputs, never the full target array or a group of activations.
        rows = (indices // width) % len(samples)
        states = flat[indices].astype(dtype)
        if limit is not None:
            # A worker with no live rows must still participate in the
            # tensor collectives of its peers. Padding can be out of domain.
            states = jnp.where(count != 0, states, samples[rows])
        return model(states, rows)

    # Repeat the first live target and its matching owner in the last tile.
    # An empty cooperating worker substitutes valid source configurations.
    indices = jnp.where(
        jnp.arange(len(order), dtype=order.dtype) < count, order, order[0]
    )
    logs = _map_live_tiles(
        evaluate, indices.reshape(chunks, tile), count if limit is None else limit, axes
    )
    return logs.reshape(-1).at[rank].get(unique_indices=True).reshape(active.shape)


def _unbounded_logs(apply, variables, samples, targets, mels, chunk_size):
    """Keep vectorized differentiation when the whole input fits in one call."""

    def vectorized(v, x, y, m):
        logs = _local_logs(apply, v, x, y, m, chunk_size, select=False)
        return jnp.where(m != 0, logs, 0)

    def tiled(v, x, y, m):
        logs = _local_logs(apply, v, x, y, m, chunk_size)
        # Match the primal even on slots discarded by the estimator.
        return jnp.where(m != 0, logs, 0)

    args = (variables, samples, targets, mels)
    # A user callable can close over differentiable values in addition to
    # its parameter tree. In that case keep every dependency visible to AD
    # instead of hiding one behind a custom derivative boundary.
    converted, captured = jax.closure_convert(tiled, *args)
    if captured:
        return converted(*args, *captured)

    @jax.custom_jvp
    def evaluate(*inputs):
        return converted(*inputs)

    @evaluate.defjvp
    def derivative(primals, tangents):
        # A cond between tiled and dense pullbacks would reserve both
        # residual layouts or force an extra model pass. Let JAX differentiate
        # the same masked wavefunction in one call, including exact updates.
        return jax.jvp(vectorized, primals, tangents)

    return evaluate(*args)


def padded_log_values(
    apply: Any,
    variables: Any,
    samples: jax.Array,
    targets: jax.Array,
    mels: jax.Array,
    *,
    chunk_size: int | None,
    local: bool | None = None,
    cooperative: bool = False,
) -> jax.Array:
    """Evaluate connected log amplitudes for one or more padded operators.

    The final two axes of `mels` are source rows and connection slots.
    `targets` has one additional trailing configuration axis. Only amplitudes
    at nonzero matrix elements are defined. Callers must mask differences
    before exponentiation, including for zero-amplitude source states.

    By default, select tiles only on a single device or inside a manual
    work shard. Pass `local=True` for inputs known to occupy one device of
    a larger mesh. For a tensor-parallel model, cooperative evaluation
    synchronizes the number of tiles before entering model collectives.
    It never exchanges connected configurations between work groups.
    An explicit chunk size bounds each target call.
    Without one, the dense branch is unchunked and the sparse branch
    balances the number of calls against unused rows in its last tile
    in units of one source batch.

    When the whole input fits in one model call, independent workers can
    differentiate the fully vectorized, sanitized expression. Cooperating
    workers share a schedule for both the primal and its pullback, including
    during reverse-mode rematerialization.
    """
    if chunk_size is not None and chunk_size <= 0:
        raise NeuralqxValueError("chunk_size must be positive.")
    if (
        samples.ndim != 2
        or mels.ndim < 2
        or mels.shape[-2] != len(samples)
        or targets.shape != (*mels.shape, samples.shape[-1])
    ):
        raise NeuralqxValueError(
            "Expected samples (batch, sites), targets (..., batch, slots, sites) "
            "and matrix elements (..., batch, slots)."
        )
    if not cooperative and local is not True and jax.device_count() > 1:
        from neuralqx.jax.tensor_parallel import network_sharding_enabled
        from neuralqx.jax.tensor_parallel import tensor_partition_count

        # A pure tensor mesh has one replicated batch. On a mixed mesh we
        # may permute rows only after entering the manual work partition.
        if network_sharding_enabled():
            workers = tensor_partition_count()
            cooperative = workers > 1 and (
                bool(_axes(samples)) or workers == jax.device_count()
            )
    if cooperative:
        from neuralqx.utils.frameworks.tensor_parallel import prepare_tensor_evaluation

        # A tensor contraction may communicate inside the model. Never
        # independently select model branches on different work partitions.
        apply, variables = prepare_tensor_evaluation(apply, variables)
        return _local_logs(
            apply, variables, samples, targets, mels, chunk_size, cooperative=True
        )
    if local is None:
        local = bool(_axes(samples)) or jax.device_count() == 1
    if local and (chunk_size is None or chunk_size >= mels.size):
        return _unbounded_logs(apply, variables, samples, targets, mels, chunk_size)
    return _local_logs(
        apply, variables, samples, targets, mels, chunk_size, select=local
    )


def _local_logs(
    apply,
    variables,
    samples,
    targets,
    mels,
    chunk_size,
    *,
    select=True,
    cooperative=False,
):
    active = mels != 0
    size = active.size
    rows = len(samples)

    axes = _axes(samples) | _axes(active) | _axes(targets)

    def dense(safe):
        # Build owners from row indices, avoiding overflow of a flat index
        # on very wide operators when JAX uses 32-bit integers.
        owners = jnp.broadcast_to(
            jnp.arange(rows, dtype=jnp.int32)[:, None], active.shape
        ).reshape(-1)
        logs = apply_connected(
            apply,
            variables,
            samples,
            safe.reshape((size, samples.shape[-1])),
            owners,
            chunk_size=chunk_size,
        )
        return _vary_like(logs.reshape(active.shape), axes)

    def masked():
        return dense(jnp.where(active[..., None], targets, samples[:, None, :]))

    if not select or not size:
        return masked()

    # With r candidate targets per source, a tile of sqrt(r) source batches
    # balances the maximum number of launches with the final tile's slack.
    tile = (
        chunk_size
        if chunk_size is not None and chunk_size < size
        else rows * isqrt(size // rows)
    )
    if tile == size:
        return masked()

    capacity = ((size + tile - 1) // tile) * tile
    if capacity > jnp.iinfo(jnp.int32).max and not jax.config.x64_enabled:
        # Never let a narrow prefix counter silently wrap around.
        return masked()
    count = jnp.sum(
        active, dtype=jnp.int32 if capacity <= jnp.iinfo(jnp.int32).max else jnp.int64
    )
    last_start = ((size - 1) // tile) * tile

    if cooperative:
        # Rank live connections locally, then share only a scalar upper
        # bound. Every work group executes exactly the same number of model
        # calls. Never batch this predicate with vmap (which evaluates both
        # arms of cond). The tensor axis is compiler-managed throughout.
        limit = jax.lax.pmax(count, tuple(sorted(axes))) if axes else count

        def compact():
            return _packed_logs(
                apply,
                variables,
                samples,
                targets,
                active,
                count,
                tile,
                axes,
                limit=limit,
            )

        # A near-dense batch pays for the prefix scan and target gathers
        # without eliminating a full group in _map_live_tiles. Keep its
        # original contiguous scan unless at least one group can be saved.
        chunks = capacity // tile
        threshold = (chunks - isqrt(chunks)) * tile
        return jax.lax.cond(
            limit <= threshold, jax.checkpoint(compact), jax.checkpoint(masked)
        )

    if chunk_size is not None and size % chunk_size and chunk_size < size:
        # A partial final batch already needs a padded input buffer. Fuse
        # sanitation into its construction rather than reading all targets
        # once more to certify whether padding contains valid states.
        direct = count > last_start

        def direct_logs(x):
            return dense(jnp.where(active[..., None], x, samples[:, None, :]))

    else:

        def safe_padding():
            # Fewer than one tile's worth of holes remain. Gather just those
            # rows when their input traffic plus the index buffers is smaller
            # than a pass over all configurations.
            bound = size - last_start
            row_bytes = targets.shape[-1] * targets.dtype.itemsize
            index_bytes = count.dtype.itemsize
            if (size - 2 * bound) * row_bytes > (size + bound) * index_bytes:
                return _padding_matches(samples, targets, active, count, bound, axes)
            return _vary_like(
                jnp.all(active[..., None] | (targets == samples[:, None, :])), axes
            )

        # Only inspect the padding when compaction cannot save a tile.
        # Equality with the sampled state certifies that even a model with a
        # restricted domain can evaluate those slots without sanitizing them.
        direct = jax.lax.cond(
            (count > last_start) & (count < size),
            safe_padding,
            lambda: _vary_like(count == size, axes),
        )

        def direct_logs(x):
            return dense(x.astype(jnp.result_type(x, samples)))

    def packed_logs(x):
        return _packed_logs(apply, variables, samples, x, active, count, tile, axes)

    # Checkpoint each branch at the same input shape. The transpose can
    # then share the original target buffer instead of retaining both its
    # flattened and chunked representations as separate cond residuals.
    return jax.lax.cond(
        direct, jax.checkpoint(direct_logs), jax.checkpoint(packed_logs), targets
    )
