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


"""Constructive projection onto a U(1) gauge-fixing slice.

gauge invariant U(1) spaces keep free-edge values and reconstruct every slave
edge from the configured dependency topology. These helpers operate on
state arrays with arbitrary leading batch axes.
"""

from __future__ import annotations

from numbers import Integral
from typing import Any

import jax
import jax.numpy as jnp

from neuralqx.hilbert.u1.utils.arithmetic import signed_modular_sum


def reimpose_gauge_fixing_batch(space: Any, states: jax.Array) -> jax.Array:
    """Recompute dependent charges without merging sharded batch axes.

    Args:
        space: gauge invariant U(1) Hilbert space.
        states: State array with trailing dimension ``space.size``.

    Returns:
        State batch with every slave edge reconstructed in topological order.
    """
    out = states
    for slave, fixers in zip(space.topology.slave_topo, space.topology.slave_fixers):
        out = _set_slave_for_all_gauges(space, out, slave, fixers)
    return out


def _set_slave_for_all_gauges(
    space: Any,
    states: jax.Array,
    slave: int,
    fixers: tuple[tuple[int, int], ...],
) -> jax.Array:
    """Sets one slave edge for every gauge component.

    Args:
        space: gauge invariant U(1) Hilbert space.
        states: State array with trailing dimension ``space.size``.
        slave: Base edge index reconstructed by the relation.
        fixers: Signed source base edges.

    Returns:
        Updated state batch with the slave edge assigned for all gauge
        dimensions.
    """
    out = states
    for gauge in range(space.gauge_dimensions):
        lhs_site = gauge * space.tiny_size + slave
        value = _relation_value(
            out,
            gauge * space.tiny_size,
            fixers,
            q_min=space.q_min,
            step=space.q_step,
            local_size=space.local_size,
        )
        out = out.at[..., lhs_site].set(value)
    return out


def _relation_value(
    states: jax.Array,
    offset: int,
    sources: tuple[tuple[int, int], ...],
    *,
    q_min: int | float,
    step: int | float,
    local_size: int,
) -> jax.Array:
    """Evaluate the same signed relation for both decoding and validation."""
    sites = jnp.asarray([offset + edge for edge, _ in sources], jnp.int32)
    charges = jnp.take(states, sites, axis=-1)
    signs = tuple(sign for _, sign in sources)
    if (
        isinstance(q_min, Integral)
        and isinstance(step, Integral)
        and jnp.issubdtype(states.dtype, jnp.signedinteger)
    ):
        origin, spacing = int(q_min), int(step)
        end = origin + spacing * (local_size - 1)
        bound = len(signs) * max(abs(origin), abs(end)) + abs(origin)
        # A static bound keeps ordinary small-charge kernels unchanged. At
        # larger offsets float32 division can move a value across a half tick,
        # and a signed sum can overflow before it is wrapped.
        if bound >= 2**22:
            return _integer_relation(charges, signs, origin, spacing, local_size)
    return signed_modular_sum(
        charges,
        signs,
        q_min=q_min,
        step=step,
        local_size=local_size,
        dtype=states.dtype,
    )


def _integer_relation(
    charges: jax.Array, signs: tuple[int, ...], origin: int, step: int, size: int
) -> jax.Array:
    """Wrap a signed charge sum exactly, even with 64 bit mode disabled."""
    # Write each charge as origin + step * digit. The fractional part of
    # the target index depends only on the relation, so compute it on the host.
    offset, remainder = divmod((sum(signs) - 1) * origin, step)
    delta = 2 * abs(remainder) - abs(step)
    if delta > 0:
        offset += 1
    start = jnp.asarray(origin, dtype=charges.dtype)
    unsigned = jnp.uint32 if charges.dtype.itemsize <= 4 else jnp.uint64
    distance = charges.astype(unsigned) - start.astype(unsigned)
    digits = (distance if step > 0 else -distance) // unsigned(abs(step))

    # Two residues modulo a positive int32 dimension always fit in uint32.
    # Reduce before adding the next digit to avoid overflow at high valence.
    modulus = unsigned(size)
    index = jnp.full(charges.shape[:-1], offset % size, dtype=unsigned)
    for i, sign in enumerate(signs):
        digit = digits[..., i]
        index = index + (digit if sign > 0 else modulus - digit)
        index = jnp.where(index >= modulus, index - modulus, index)
    if delta == 0:
        # Round ties to even using the parity before modular reduction.
        parity = (jnp.sum(digits, axis=-1, dtype=unsigned) + (offset & 1)) & 1
        index = (index + parity) % modulus
    return start + index.astype(charges.dtype) * jnp.asarray(step, dtype=charges.dtype)
