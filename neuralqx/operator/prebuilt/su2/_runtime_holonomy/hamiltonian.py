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


"""Contract the volume insertion at the base vertex of a Euclidean constraint loop."""

from functools import partial
from itertools import product

import jax.numpy as jnp
import numpy as np

import jax

from .._runtime_recoupling.basis import path_basis
from .._runtime_recoupling.basis import path_index
from .._runtime_recoupling.basis import path_shape
from .._runtime_recoupling.contractions import reduced_product
from .._runtime_recoupling.tensors import density_action
from .._runtime_recoupling.tensors import fusion_overlap
from .._runtime_recoupling.tensors import insertion_ranks
from .._runtime_recoupling.wigner import phase
from .batching import _map_distinct
from .inputs import valid_path
from .volume import solve_volume


def insertion_left(bra, bp, modified, kp, incoming, outgoing, segment, logs):
    weight = phase((bra[segment] - modified[segment] - 1) // 2) * jnp.sqrt(
        (modified[segment] + 1.0) / (bra[segment] + 1.0)
    )
    return weight * reduced_product(
        bra,
        bp,
        modified,
        kp,
        (incoming, outgoing, segment),
        insertion_ranks(len(bra), incoming, outgoing, segment),
        logs,
    )


def insertion_action(
    bra, basis, modified, vector, incoming, outgoing, segment, logs, cutoff
):
    ranks = insertion_ranks(len(bra), incoming, outgoing, segment)
    if not ranks:
        return jnp.zeros((*basis.shape[:-1], *vector.shape[1:]), dtype=jnp.float64)
    # A rank-r tensor changes a doubled intermediate spin by at most r.
    # Enumerate this exact stencil instead of every pair of intertwiners.
    bounds = tuple(max(path[i] for path, _ in ranks) for i in range(1, len(bra) - 1))
    width = int(np.prod(path_shape(cutoff + 1, len(bra), 1), dtype=object))
    if int(np.prod(tuple(r + 1 for r in bounds), dtype=object)) < width:
        shifts = tuple(product(*(range(-r, r + 1, 2) for r in bounds)))
        candidates = jnp.broadcast_to(
            basis[:, None, :], (len(basis), len(shifts), len(bra))
        )
        candidates = candidates.at[..., 0].set(modified[0])
        candidates = candidates.at[..., 1:-1].add(
            jnp.asarray(shifts, dtype=basis.dtype)
        )
        candidates = candidates.at[..., -1].set(1)
        indices, valid = path_index(modified, candidates, cutoff + 1, 1)
        valid &= valid_path(modified, candidates)
        left = insertion_left(
            bra,
            basis[:, None, :],
            modified,
            candidates,
            incoming,
            outgoing,
            segment,
            logs,
        )
        if vector.ndim == 2:
            return jnp.sum(
                jnp.where(valid[..., None], left[..., None] * vector[indices], 0.0),
                axis=1,
            )
        return jnp.sum(jnp.where(valid, left * vector[indices], 0.0), axis=-1)
    intermediate, _ = path_basis(modified, cutoff + 1, 1)
    left = insertion_left(
        bra,
        basis[:, None, :],
        modified,
        intermediate[None, :, :],
        incoming,
        outgoing,
        segment,
        logs,
    )
    return left @ vector


@partial(
    jax.jit, static_argnames=("incoming", "outgoing", "cutoff", "volume", "adjoint")
)
def hamiltonian_branch(
    spins,
    fixed,
    changes,
    logs,
    columns,
    matrices=(),
    *,
    incoming,
    outgoing,
    cutoff,
    triples,
    volume,
    adjoint,
):
    target = spins.at[incoming].add(changes[0]).at[outgoing].add(changes[1])
    safe = jnp.clip(target, 0, cutoff)
    basis, valid = path_basis(safe, cutoff, 0)
    valid &= jnp.all(target == safe)
    result_shape = (len(basis), *columns[0][0].shape[1:]) if adjoint else (len(basis),)
    result = jnp.zeros(result_shape, dtype=jnp.float64)
    for segment in range(len(spins)):
        if segment in (incoming, outgoing):
            continue
        indices = (outgoing, incoming, segment)
        inversions = sum(
            indices[a] > indices[b] for a in range(3) for b in range(a + 1, 3)
        )
        orientations = jnp.asarray(triples, dtype=jnp.int32)
        sign = ((-1) ** inversions) * jnp.sum(
            jnp.where(
                jnp.all(orientations[:, :3] == jnp.asarray(sorted(indices)), axis=-1),
                orientations[:, 3],
                0,
            )
        )

        def segment_value(_, segment=segment):
            total = jnp.zeros(result_shape, dtype=jnp.float64)
            for position, shift in enumerate((-1, 1)):
                ket = spins if adjoint else safe
                modified = ket.at[segment].add(shift)
                # This is the internal covariant leg. Its upper spin is one
                # doubled unit above the external cutoff after upward fusion.
                modified = jnp.maximum(modified, 0)
                intermediate, mask = path_basis(modified, cutoff + 1, 1)
                if adjoint:
                    values = insertion_action(
                        safe,
                        basis,
                        modified,
                        columns[segment][position],
                        incoming,
                        outgoing,
                        segment,
                        logs,
                        cutoff,
                    )
                else:
                    left = insertion_left(
                        spins,
                        fixed,
                        modified,
                        intermediate,
                        incoming,
                        outgoing,
                        segment,
                        logs,
                    )
                    left = jnp.where(mask & (ket[segment] + shift >= 0), left, 0.0)
                    if len(matrices):
                        action = matrices[segment, position] @ left
                    else:
                        _, _, apply_q, bound = density_action(
                            modified, cutoff + 1, triples, logs
                        )
                        action = solve_volume(apply_q, left, bound, volume, mask)
                    right = fusion_overlap(
                        modified,
                        intermediate[:, None, :],
                        safe,
                        basis[None, :, :],
                        ((segment, -1),),
                        logs,
                        bra_total=1,
                        bra_m=-1,
                    )
                    values = action @ right
                total = total + values
            return total

        result = result - sign * jax.lax.cond(
            sign != 0,
            segment_value,
            lambda _: jnp.zeros(result_shape, dtype=jnp.float64),
            operand=None,
        )
    ratio = ((safe[incoming] + 1.0) * (safe[outgoing] + 1.0)) / (
        (spins[incoming] + 1.0) * (spins[outgoing] + 1.0)
    )
    normalization = ratio ** (-0.25 if adjoint else 0.25)
    mask = valid[:, None] if result.ndim == 2 else valid
    return basis, jnp.where(mask, normalization * result, 0.0), valid


@partial(
    jax.jit, static_argnames=("incoming", "outgoing", "cutoff", "volume", "adjoint")
)
def hamiltonian_branches(
    spins,
    fixed,
    changes,
    logs,
    columns,
    matrices=(),
    *,
    incoming,
    outgoing,
    cutoff,
    triples,
    volume,
    adjoint,
):
    def calculate(index):
        return hamiltonian_branch(
            spins,
            fixed,
            changes[index],
            logs,
            columns,
            matrices[index] if len(matrices) else (),
            incoming=incoming,
            outgoing=outgoing,
            cutoff=cutoff,
            triples=triples,
            volume=volume,
            adjoint=adjoint,
        )

    return jax.lax.map(calculate, jnp.arange(len(changes)))


@partial(
    jax.jit,
    static_argnames=(
        "incoming",
        "outgoing",
        "cutoff",
        "volume",
        "adjoint",
        "deduplicate",
    ),
)
def batch_hamiltonian_branches(
    spins,
    paths,
    logs,
    columns,
    matrices=(),
    *,
    incoming,
    outgoing,
    cutoff,
    triples,
    volume,
    adjoint,
    deduplicate=True,
):
    degree = spins.shape[-1]
    changes = jnp.asarray(tuple(product((-1, 1), repeat=2)), dtype=jnp.int32)

    def evaluate(key, extra):
        cols, bank = extra
        return hamiltonian_branches(
            key[:degree],
            key[degree:],
            changes,
            logs,
            cols,
            bank,
            incoming=incoming,
            outgoing=outgoing,
            cutoff=cutoff,
            triples=triples,
            volume=volume,
            adjoint=adjoint,
        )

    width = int(np.prod(path_shape(cutoff + 1, degree, 1), dtype=object))
    return _map_distinct(
        jnp.concatenate((spins, paths), axis=-1),
        evaluate,
        (columns, matrices),
        sequential=volume.method == "auto"
        and 0 < volume.spectral_max_dimension < width,
        deduplicate=deduplicate,
    )


@partial(jax.jit, static_argnames=("incoming", "outgoing", "cutoff"))
def _hamiltonian_labels(spins, *, incoming, outgoing, cutoff):
    changes = jnp.asarray(tuple(product((-1, 1), repeat=2)), dtype=spins.dtype)

    def row(source):
        def branch(change):
            target = source.at[incoming].add(change[0]).at[outgoing].add(change[1])
            safe = jnp.clip(target, 0, cutoff)
            basis, valid = path_basis(safe, cutoff, 0)
            return basis[..., 1:-2], valid & jnp.all(target == safe)

        return jax.vmap(branch)(changes)

    return jax.vmap(row)(spins)
