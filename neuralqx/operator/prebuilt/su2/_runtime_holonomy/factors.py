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


"""Reuse the volume columns and base-vertex amplitudes shared by several regulator loops."""

from functools import partial

import jax.numpy as jnp
import numpy as np

import jax

from .._cache import cached_map
from .._runtime_recoupling.basis import path_basis
from .._runtime_recoupling.basis import path_index
from .._runtime_recoupling.basis import path_shape
from .hamiltonian import batch_hamiltonian_branches
from .inputs import local_inputs
from .kernel import SectorLoopKernel
from .volume import _volume_matrix_bank
from .volume import adjoint_columns
from .volume import batch_adjoint_columns


@partial(jax.jit, static_argnames=("cutoff", "volume"))
def _sector_adjoint_columns(spins, logs, matrices, *, cutoff, triples, volume):
    def sector(source, bank):
        basis, valid = path_basis(source, cutoff, 0)
        columns = jax.vmap(
            lambda path: adjoint_columns(
                source, path, logs, cutoff, triples, volume, bank
            )
        )(basis)
        return jax.tree_util.tree_map(
            lambda a: jnp.where(valid[:, None], a, 0.0).T, columns
        )

    return jax.vmap(sector)(spins, matrices)


@partial(jax.jit, static_argnames=("cutoff",))
def _sector_column_indices(keys, *, cutoff):
    degree = keys.shape[-1] // 2
    indices, valid = jax.vmap(lambda s, p: path_index(s, p, cutoff, 0))(
        keys[:, :degree], keys[:, degree:]
    )
    return indices, valid


def _cache_whole_sector(states):
    # CPU blocks compress well. Device storage keeps only requested source
    # columns so a bounded uncompressed cache can retain the active sectors.
    return next(iter(states.devices())).platform != "gpu"


def cached_vertex_factors(states, kernels):
    """Reuse the constraint insertion across loops based at the same vertex.

    The result contains one factor array per loop in input order. Returning
    `None` lets traced or distributed evaluation calculate its factors directly.
    """
    if (
        isinstance(states, jax.core.Tracer)
        or len(states.devices()) != 1
        or not kernels
        or not isinstance(kernels[0], SectorLoopKernel)
    ):
        return None
    kernel = kernels[0]
    edges = kernel.vertex_edges[kernel.special]
    sites = kernel.channel_sites[kernel.special]
    degree = len(edges)
    keys, _, _ = local_inputs(states, edges=edges, sites=sites)
    pairs = tuple(
        dict.fromkeys((k.incoming[k.special], k.outgoing[k.special]) for k in kernels)
    )
    width = int(np.prod(path_shape(kernel.cutoff, degree, 0), dtype=object))
    covariant_width = int(
        np.prod(path_shape(kernel.cutoff + 1, degree, 1), dtype=object)
    )
    whole_sector = (
        kernel.adjoint
        and _cache_whole_sector(states)
        and width <= 16
        and kernel.volume.method != "srq"
        and covariant_width <= kernel.volume.spectral_max_dimension
    )
    # A global orientation flip preserves the volume but reverses the signed
    # constraint. Canonicalise the cache key and restore the sign on output.
    orientation = -1 if next((t[3] for t in kernel.triples if t[3]), 1) < 0 else 1
    triples = tuple((*t[:3], orientation * t[3]) for t in kernel.triples)

    def evaluate(rows, _):
        spins = rows[:, :degree]
        # A complete adjoint block uses the columns directly. The single-path
        # argument is unused in that branch and needs no basis construction.
        paths = jnp.zeros_like(spins) if whole_sector else rows[:, degree:]
        columns = ()
        if kernel.adjoint:
            bank = _volume_matrix_bank(
                spins,
                kernel.logs,
                cutoff=kernel.cutoff,
                triples=triples,
                volume=kernel.volume,
            )
            columns = (
                _sector_adjoint_columns(
                    spins,
                    kernel.logs,
                    bank,
                    cutoff=kernel.cutoff,
                    triples=jnp.asarray(triples),
                    volume=kernel.volume,
                )
                if whole_sector
                else batch_adjoint_columns(
                    spins,
                    paths,
                    kernel.logs,
                    bank,
                    cutoff=kernel.cutoff,
                    triples=jnp.asarray(triples),
                    volume=kernel.volume,
                )
            )
        result = []
        for inc, out in pairs:
            bank = (
                ()
                if kernel.adjoint
                else _volume_matrix_bank(
                    spins,
                    kernel.logs,
                    cutoff=kernel.cutoff,
                    triples=triples,
                    volume=kernel.volume,
                    incoming=inc,
                    outgoing=out,
                )
            )
            _, values, _ = batch_hamiltonian_branches(
                spins,
                paths,
                kernel.logs,
                columns,
                bank,
                incoming=inc,
                outgoing=out,
                cutoff=kernel.cutoff,
                triples=jnp.asarray(triples),
                volume=kernel.volume,
                adjoint=kernel.adjoint,
                deduplicate=False,
            )
            result.append(values)
        return jnp.stack(result, axis=1)

    # Cache all based-loop factors for one local state together. A hit now
    # bypasses the volume calculation, and labels need no cache storage.
    columns, valid = (
        _sector_column_indices(keys, cutoff=kernel.cutoff)
        if whole_sector
        else (None, None)
    )
    values = cached_map(
        keys[:, :degree] if whole_sector else keys,
        evaluate,
        token=(
            "vertex-sector" if whole_sector else "vertex",
            degree,
            pairs,
            kernel.cutoff,
            triples,
            kernel.volume,
            kernel.adjoint,
            len(kernel.logs),
        ),
        compress=whole_sector,
        columns=columns,
    )
    if whole_sector:
        values = jnp.where(valid[:, None, None, None], values, 0.0)
    values = orientation * values
    return tuple(
        values[:, pairs.index((k.incoming[k.special], k.outgoing[k.special]))]
        for k in kernels
    )
