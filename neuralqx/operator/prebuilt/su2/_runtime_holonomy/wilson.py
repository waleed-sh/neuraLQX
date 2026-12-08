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


"""Evaluate fundamental holonomy factors at ordinary loop vertices."""

from functools import partial
from itertools import product

import jax.numpy as jnp

import jax

from .._runtime_recoupling.contractions import reduced_product
from .._runtime_recoupling.tensors import loop_ranks
from .batching import _map_distinct
from .inputs import state_path
from .inputs import valid_path


@partial(jax.jit, static_argnames=("incoming", "outgoing", "adjoint"))
def ordinary_branches(
    spins, fixed, targets, channels, logs, *, incoming, outgoing, adjoint
):
    def element(target, channel):
        path = state_path(target, channel)
        b, bp, k, kp = (
            (target, path, spins, fixed) if adjoint else (spins, fixed, target, path)
        )
        value = reduced_product(
            b,
            bp,
            k,
            kp,
            (incoming, outgoing),
            loop_ranks(len(spins), incoming, outgoing),
            logs,
        )
        norm = (
            ((k[incoming] + 1.0) * (k[outgoing] + 1.0))
            / ((b[incoming] + 1.0) * (b[outgoing] + 1.0))
        ) ** 0.25
        return value * norm, valid_path(target, path)

    return jax.vmap(jax.vmap(element, in_axes=(None, 0)), in_axes=(0, None))(
        targets, channels
    )


@partial(jax.jit, static_argnames=("incoming", "outgoing", "cutoff", "adjoint"))
def batch_ordinary_branches(
    spins, paths, moves, logs, *, incoming, outgoing, cutoff, adjoint
):
    degree = spins.shape[-1]
    changes = jnp.asarray(tuple(product((-1, 1), repeat=2)), dtype=jnp.int32)

    def evaluate(key, _):
        source, path = key[:degree], key[degree:]
        target = jnp.broadcast_to(source, (4, degree))
        target = (
            target.at[:, incoming].add(changes[:, 0]).at[:, outgoing].add(changes[:, 1])
        )
        target = jnp.clip(target, 0, cutoff)
        return ordinary_branches(
            source,
            path,
            target,
            path[1:-2] + moves,
            logs,
            incoming=incoming,
            outgoing=outgoing,
            adjoint=adjoint,
        )

    # Small fundamental factors are cheap to evaluate in parallel on GPUs.
    # Sorting and iterating over 32-row blocks costs more than duplicate work
    # there. Select at lowering time so enclosing JITs keep the CPU policy.
    return jax.lax.platform_dependent(
        jnp.concatenate((spins, paths), axis=-1),
        cpu=lambda keys: _map_distinct(keys, evaluate),
        default=lambda keys: jax.vmap(lambda key: evaluate(key, ()))(keys),
    )
