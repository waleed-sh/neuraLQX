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


"""Contract a chain of reduced tensors along a left-associated coupling path."""

from functools import partial

import jax.numpy as jnp

import jax

from .wigner import phase
from .wigner import six_j
from .wigner import triangle


def _transfer_dynamic(pb, jb, ab, pk, jk, ak, rank, local_rank, target_rank, logs):
    def identity(_):
        return jax.lax.cond(
            rank == 0,
            lambda _: ((pb == pk) & (jb == jk) & (ab == ak)).astype(jnp.float64),
            lambda _: (
                phase((pb + jk + ak + rank) // 2)
                * jnp.sqrt((pb + 1.0) * (ak + 1.0))
                * six_j(pb, ab, jk, ak, pk, rank, logs)
                * (jb == jk)
            ),
            operand=None,
        )

    def inserted(_):
        pkx, pbx, jkx, jbx, akx, abx = (
            jnp.asarray(x)[..., None] for x in (pk, pb, jk, jb, ak, ab)
        )
        offsets = jnp.arange(3)
        x = jbx - rank + 2 * offsets
        terms = (
            phase(x)
            * (x + 1)
            * six_j(pkx, jkx, akx, target_rank, abx, x, logs)
            * six_j(rank, local_rank, target_rank, jkx, x, jbx, logs)
            * six_j(pbx, jbx, abx, x, pkx, rank, logs)
        )
        result = jnp.sum(jnp.where(offsets <= rank, terms, 0.0), axis=-1)
        return (
            jnp.sqrt((pb + 1.0) * (jb + 1.0) * (ak + 1.0) * (target_rank + 1.0))
            * result
        )

    def nontrivial(_):
        return jax.lax.cond(
            rank == 0,
            lambda _: _transfer_second(pb, jb, ab, pk, jk, ak, local_rank, logs),
            lambda _: jax.lax.cond(
                target_rank == 0,
                lambda _: _transfer_scalar(
                    pb, jb, ab, pk, jk, ak, rank, local_rank, logs
                ),
                inserted,
                operand=None,
            ),
            operand=None,
        )

    return jax.lax.cond(local_rank == 0, identity, nontrivial, operand=None)


def _transfer_second(pb, jb, ab, pk, jk, ak, local_rank, logs, *, max_terms=4):
    # With incoming rank zero the 9j sum reduces to a single 6j symbol.
    return (
        (pb == pk)
        * phase((pb + jk + ab + local_rank) // 2)
        * jnp.sqrt((jb + 1.0) * (ak + 1.0))
        * six_j(jb, ab, pb, ak, jk, local_rank, logs, max_terms=max_terms)
    )


def _transfer_scalar(pb, jb, ab, pk, jk, ak, rank, local_rank, logs, *, max_terms=4):
    # Closing the tensor to a scalar fixes the intermediate 9j summation index.
    return (
        (ab == ak)
        * (rank == local_rank)
        * phase((pk + ak + rank + jb) // 2)
        * jnp.sqrt((pb + 1.0) * (jb + 1.0) / (rank + 1.0))
        * six_j(pb, jb, ab, jk, pk, rank, logs, max_terms=max_terms)
    )


@partial(jax.jit, static_argnames=("rank", "local_rank", "target_rank"))
def _transfer_static(pb, jb, ab, pk, jk, ak, logs, *, rank, local_rank, target_rank):
    if local_rank == 0:
        if rank == 0:
            return ((pb == pk) & (jb == jk) & (ab == ak)).astype(jnp.float64)
        return (
            phase((pb + jk + ak + rank) // 2)
            * jnp.sqrt((pb + 1.0) * (ak + 1.0))
            * six_j(pb, ab, jk, ak, pk, rank, logs, max_terms=rank + 1)
            * (jb == jk)
        )
    if rank == 0:
        return _transfer_second(
            pb, jb, ab, pk, jk, ak, local_rank, logs, max_terms=local_rank + 1
        )
    if target_rank == 0:
        return _transfer_scalar(
            pb, jb, ab, pk, jk, ak, rank, local_rank, logs, max_terms=rank + 1
        )
    pkx, pbx, jkx, jbx, akx, abx = (
        jnp.asarray(x)[..., None] for x in (pk, pb, jk, jb, ak, ab)
    )
    x = jbx - rank + 2 * jnp.arange(rank + 1)
    terms = (
        phase(x)
        * (x + 1)
        * six_j(pkx, jkx, akx, target_rank, abx, x, logs, max_terms=target_rank + 1)
        * six_j(
            rank,
            local_rank,
            target_rank,
            jkx,
            x,
            jbx,
            logs,
            max_terms=min(rank, local_rank, target_rank) + 1,
        )
        * six_j(pbx, jbx, abx, x, pkx, rank, logs, max_terms=rank + 1)
    )
    return jnp.sqrt(
        (pb + 1.0) * (jb + 1.0) * (ak + 1.0) * (target_rank + 1.0)
    ) * jnp.sum(terms, axis=-1)


def _contract_program(bra, bp, ket, kp, local, ranks, logs):
    shape = jnp.broadcast_shapes(bp.shape[:-1], kp.shape[:-1])
    bp, kp = jnp.broadcast_to(bp, (*shape, len(bra))), jnp.broadcast_to(
        kp, (*shape, len(bra))
    )

    def step(i, amplitude):
        return amplitude * _transfer_dynamic(
            bp[..., i - 1],
            bra[i],
            bp[..., i],
            kp[..., i - 1],
            ket[i],
            kp[..., i],
            ranks[i - 1],
            local[i],
            ranks[i],
            logs,
        )

    if not len(bra):
        return jnp.ones(shape, dtype=jnp.float64)
    first = (
        (bp[..., 0] == bra[0])
        & (kp[..., 0] == ket[0])
        & triangle(bra[0], ket[0], local[0])
    )
    return jax.lax.fori_loop(1, len(bra), step, first.astype(jnp.float64))


def reduced_product(bra, bp, ket, kp, legs, rank_weights, logs):
    shape = jnp.broadcast_shapes(bp.shape[:-1], kp.shape[:-1])
    result = 0.0
    for ranks, weight in rank_weights:
        amplitude = jnp.ones(shape, dtype=jnp.float64)
        # These ranks and insertion sites belong to the operator, not the
        # sampled state. Resolve their branches before tracing the kernel.
        for i, target_rank in enumerate(ranks):
            pb, pk = (bp[..., i - 1], kp[..., i - 1]) if i else (0, 0)
            rank = ranks[i - 1] if i else 0
            if i == 0:
                # Coupling the first leg to spin zero introduces no recoupling.
                factor = (
                    (bp[..., 0] == bra[0])
                    & (kp[..., 0] == ket[0])
                    & triangle(bra[0], ket[0], int(i in legs))
                )
            else:
                factor = _transfer_static(
                    pb,
                    bra[i],
                    bp[..., i],
                    pk,
                    ket[i],
                    kp[..., i],
                    logs,
                    rank=rank,
                    local_rank=int(i in legs),
                    target_rank=target_rank,
                )
            amplitude = amplitude * factor
        result = result + weight * amplitude
    return result
