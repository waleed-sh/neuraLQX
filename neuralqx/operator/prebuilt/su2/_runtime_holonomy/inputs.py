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


"""Recover local spins and full coupling paths from flat spin network configurations."""

from functools import partial

import jax.numpy as jnp

import jax

from .._runtime_recoupling.wigner import triangle


def state_path(spins, channels):
    """Restore the fixed endpoints omitted from an invariant state's channel labels."""
    if len(spins) == 0:
        return spins
    if len(spins) == 1:
        return spins
    if len(spins) == 2:
        return jnp.stack((spins[0], jnp.asarray(0, dtype=spins.dtype)))
    return jnp.concatenate(
        (spins[:1], channels, spins[-1:], jnp.zeros((1,), dtype=spins.dtype))
    )


def valid_path(spins, path):
    good, previous = True, 0
    for i in range(len(spins)):
        good &= triangle(previous, spins[i], path[..., i])
        previous = path[..., i]
    return good


@partial(jax.jit, static_argnames=("edges", "sites"))
def local_inputs(states, *, edges, sites):
    """Fuse path construction and admissibility instead of dispatching each triangle."""
    spins = states[:, jnp.asarray(edges, dtype=jnp.int32)]
    channels = states[:, jnp.asarray(sites, dtype=jnp.int32)]
    paths = jax.vmap(state_path)(spins, channels)
    return (
        jnp.concatenate((spins, paths), axis=-1),
        channels,
        jax.vmap(valid_path)(spins, paths),
    )
