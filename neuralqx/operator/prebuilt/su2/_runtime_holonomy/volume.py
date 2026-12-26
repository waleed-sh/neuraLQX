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


"""Evaluate invariant volume rows and covariant volume columns in sampled spin sectors."""

from functools import partial
from itertools import product

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

import jax

from .._cache import cached_map
from .._quadrature import _srq_residual_limit
from .._quadrature import srq_action
from .._runtime_recoupling.basis import path_basis
from .._runtime_recoupling.basis import path_shape
from .._runtime_recoupling.tensors import density_action
from .._runtime_recoupling.tensors import fusion_overlap
from .batching import _map_distinct
from .inputs import state_path
from .inputs import valid_path


def solve_volume(apply_q, vector, bound, volume, valid=None):
    """Choose by local sector dimension, with a bounded dense allocation."""

    def spectral(_):
        cap = (
            len(vector)
            if volume.method == "spectral"
            else min(len(vector), volume.spectral_max_dimension)
        )
        mask = jnp.ones(len(vector), dtype=bool) if valid is None else valid
        indices = jnp.nonzero(mask, size=cap, fill_value=0)[0]
        active = jnp.arange(cap) < jnp.sum(mask)
        columns = jax.nn.one_hot(indices, len(vector)) * active[:, None]
        matrix = jax.vmap(apply_q)(columns)[:, indices].T * active[:, None]
        eigenvalues, eigenvectors = jnp.linalg.eigh(matrix)
        # Taking a square root amplifies roundoff near a zero eigenvalue.
        # Scale the zero threshold with the block dimension and spectral radius.
        threshold = (
            32 * jnp.finfo(eigenvalues.dtype).eps * cap * jnp.max(abs(eigenvalues))
        )
        roots = jnp.sqrt(jnp.where(abs(eigenvalues) > threshold, abs(eigenvalues), 0.0))
        result = (
            (eigenvectors * roots)
            @ (eigenvectors.conj().T @ (vector[indices] * active))
        ).real
        return (
            jnp.zeros(vector.shape, dtype=result.dtype).at[indices].add(result * active)
        )

    def iterative(_):
        action, residual = srq_action(
            apply_q,
            vector,
            bound,
            order=volume.order,
            step=volume.step,
            rtol=volume.rtol,
            maxiter=volume.maxiter,
            adaptive=True,
        )
        good = jnp.max(residual) <= _srq_residual_limit(volume.rtol, residual.dtype)
        return jnp.where(good, action.real, jnp.nan)

    if volume.method == "spectral" or (
        volume.method == "auto" and len(vector) <= volume.spectral_max_dimension
    ):
        return spectral(None)
    if (
        volume.method == "auto"
        and volume.spectral_max_dimension > 0
        and valid is not None
    ):
        # The padded array can exceed the threshold even when the physical
        # sector fits. Use the number of admissible paths for this decision.
        return jax.lax.cond(
            jnp.sum(valid) <= volume.spectral_max_dimension, spectral, iterative, None
        )
    return iterative(None)


@partial(
    jax.jit, static_argnames=("degree", "cutoff", "triples", "volume", "diagnostics")
)
def invariant_volume_rows(keys, *, degree, cutoff, triples, volume, diagnostics=False):
    logs = jnp.asarray(gammaln(np.arange(4 * degree * (cutoff + 2) + 32) + 1.0))

    def row(key):
        spins = key[:degree]
        path = state_path(spins, key[degree:])
        basis, valid, apply, bound = density_action(
            spins, cutoff, triples, logs, total=0
        )
        source = jnp.all(basis == path, axis=-1).astype(jnp.float64)
        if diagnostics and volume.method == "srq":
            values, residuals = srq_action(
                apply,
                source,
                bound,
                order=volume.order,
                step=volume.step,
                rtol=volume.rtol,
                maxiter=volume.maxiter,
                adaptive=True,
            )
            values = jnp.where(
                jnp.max(residuals) <= _srq_residual_limit(volume.rtol, residuals.dtype),
                values.real,
                jnp.nan,
            )
        else:
            values = solve_volume(apply, source, bound, volume, valid)
            residuals = jnp.zeros((0,))
        result = basis[:, 1:-2], values, valid & valid_path(spins, path)
        return (*result, residuals) if diagnostics else result

    # Scalar conditionals keep small-sector diagonalization and large-sector
    # SRQ mutually exclusive even in heterogeneous batches.
    width = int(np.prod(path_shape(cutoff, degree, 0), dtype=object))
    if volume.method == "auto" and 0 < volume.spectral_max_dimension < width:
        return jax.lax.map(row, keys)
    return jax.vmap(row)(keys)


@partial(jax.jit, static_argnames=("cutoff",))
def _sector_volume_matrices(spins, logs, *, cutoff, triples):
    """Small covariant volume blocks, independent of the fusion right-hand side."""

    def matrix(sector):
        basis, valid, apply_q, _ = density_action(sector, cutoff + 1, triples, logs)
        q = jax.vmap(apply_q)(jnp.eye(len(basis), dtype=jnp.float64)).T
        eigenvalues, eigenvectors = jnp.linalg.eigh(q)
        threshold = (
            32
            * jnp.finfo(eigenvalues.dtype).eps
            * len(basis)
            * jnp.max(abs(eigenvalues))
        )
        roots = jnp.sqrt(jnp.where(abs(eigenvalues) > threshold, abs(eigenvalues), 0.0))
        result = ((eigenvectors * roots) @ eigenvectors.conj().T).real
        return jnp.where(valid[:, None] & valid[None, :], result, 0.0)

    return jax.vmap(matrix)(spins)


def _volume_matrix_bank(
    spins, logs, *, cutoff, triples, volume, incoming=None, outgoing=None
):
    """Reuse bounded small-sector matrices across all fusion vectors.

    Large rectangular sectors retain the compressed spectral/SRQ dispatcher.
    Traced execution retains the pure matrix-free path and needs no host cache.
    """
    degree = spins.shape[-1]
    width = int(np.prod(path_shape(cutoff + 1, degree, 1), dtype=object))
    if (
        volume.method == "srq"
        or width > volume.spectral_max_dimension
        or isinstance(spins, jax.core.Tracer)
        or len(spins.devices()) != 1
    ):
        return ()
    # Reversing every orientation changes Q to -Q and leaves sqrt(abs(Q))
    # unchanged. Share that volume block without changing Hamiltonian signs.
    first_sign = -1 if next((term[3] for term in triples if term[3]), 1) < 0 else 1
    triples = tuple((*term[:3], term[3] * first_sign) for term in triples)
    # Only short integer sector labels cross to the host; these operations are
    # outside JIT and avoid a new executable for each miss-batch shape.
    sectors = np.asarray(spins)
    if incoming is not None:
        changes = np.asarray(tuple(product((-1, 1), repeat=2)), dtype=sectors.dtype)
        sectors = np.broadcast_to(sectors[:, None, :], (len(sectors), 4, degree)).copy()
        sectors[:, :, incoming] += changes[:, 0]
        sectors[:, :, outgoing] += changes[:, 1]
        sectors = np.clip(sectors, 0, cutoff)
    shifts = (
        np.eye(degree, dtype=sectors.dtype)[:, None, :]
        * np.array([-1, 1])[None, :, None]
    )
    modified = np.maximum(sectors[..., None, None, :] + shifts, 0)
    shape = modified.shape[:-1]

    def evaluate(keys, _):
        return _sector_volume_matrices(
            keys, logs, cutoff=cutoff, triples=jnp.asarray(triples)
        )

    matrices = cached_map(
        jax.device_put(modified.reshape((-1, degree)), next(iter(spins.devices()))),
        evaluate,
        token=("volume-matrix", degree, cutoff, triples, len(logs)),
        compress=True,
    )
    return matrices.reshape((*shape, width, width))


@partial(jax.jit, static_argnames=("segment", "cutoff", "volume"))
def volume_column(
    spins, source_path, logs, matrix=(), *, segment, shift, cutoff, triples, volume
):
    """Apply V to one covariant fusion column shared by all loops at the base vertex."""
    modified = spins.at[segment].add(shift)
    safe = jnp.maximum(modified, 0)
    if len(matrix):
        basis, valid = path_basis(safe, cutoff + 1, 1)
    else:
        basis, valid, apply_q, bound = density_action(safe, cutoff + 1, triples, logs)
    vector = fusion_overlap(
        safe, basis, spins, source_path, ((segment, -1),), logs, bra_total=1, bra_m=-1
    )
    vector = jnp.where(valid & (modified[segment] >= 0), vector, 0.0)
    if len(matrix):
        return matrix @ vector
    return solve_volume(apply_q, vector, bound, volume, valid)


def adjoint_columns(spins, source_path, logs, cutoff, triples, volume, matrices=()):
    triples = jnp.asarray(triples, dtype=jnp.int32)
    return tuple(
        tuple(
            volume_column(
                spins,
                source_path,
                logs,
                matrices[k, position] if len(matrices) else (),
                segment=k,
                shift=shift,
                cutoff=cutoff,
                triples=triples,
                volume=volume,
            )
            for position, shift in enumerate((-1, 1))
        )
        for k in range(len(spins))
    )


@partial(jax.jit, static_argnames=("cutoff", "volume"))
def batch_adjoint_columns(
    spins, source_paths, logs, matrices=(), *, cutoff, triples, volume
):
    """Reuse identical local fusion columns within a sample batch.

    This is entirely on device, with fixed-shape sorting and bounded batches.
    Unused unique-key padding is skipped by scalar control flow, not evaluated
    as additional SRQ systems. No cutoff-wide sectors are enumerated. Optional
    small matrices are supplied by the bounded eager sector cache.
    """
    if len(matrices):
        degree = spins.shape[-1]

        def column(key, bank):
            return adjoint_columns(
                key[:degree], key[degree:], logs, cutoff, triples, volume, bank
            )

        return _map_distinct(
            jnp.concatenate((spins, source_paths), axis=-1), column, matrices
        )
    count, degree = spins.shape
    keys = jnp.concatenate((spins, source_paths), axis=-1)
    unique, inverse, counts = jnp.unique(
        keys, axis=0, return_inverse=True, return_counts=True, size=count
    )
    block = min(32, count)
    padding = (-count) % block
    unique = jnp.pad(unique, ((0, padding), (0, 0)))
    present = jnp.pad(counts > 0, (0, padding))
    width = int(np.prod(path_shape(cutoff + 1, degree, 1), dtype=object))

    def evaluate_block(data):
        rows, active = data

        def evaluate(rows):
            def column(row):
                return jnp.asarray(
                    adjoint_columns(
                        row[:degree], row[degree:], logs, cutoff, triples, volume
                    )
                )

            if volume.method == "auto" and 0 < volume.spectral_max_dimension < width:
                return jax.lax.map(column, rows)
            return jax.vmap(column)(rows)

        return jax.lax.cond(
            jnp.any(active),
            evaluate,
            lambda _: jnp.zeros((block, degree, 2, width), dtype=jnp.float64),
            rows,
        )

    result = jax.lax.map(
        evaluate_block,
        (unique.reshape((-1, block, 2 * degree)), present.reshape((-1, block))),
    ).reshape((-1, degree, 2, width))[inverse]
    return tuple(
        tuple(result[:, k, shift] for shift in range(2)) for k in range(degree)
    )


def cached_adjoint_columns(spins, paths, logs, *, cutoff, triples, volume):
    degree = spins.shape[-1]

    def evaluate(keys, _):
        return batch_adjoint_columns(
            keys[:, :degree],
            keys[:, degree:],
            logs,
            _volume_matrix_bank(
                keys[:, :degree], logs, cutoff=cutoff, triples=triples, volume=volume
            ),
            cutoff=cutoff,
            triples=jnp.asarray(triples),
            volume=volume,
        )

    return cached_map(
        jnp.concatenate((spins, paths), axis=-1),
        evaluate,
        token=("columns", degree, cutoff, triples, volume, len(logs)),
    )
