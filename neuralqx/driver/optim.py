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


"""Optimizer helpers for neuraLQX drivers."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp
import optax

import jax
from neuralqx.jax.sharding.arrays import place_global_array
from neuralqx.jax.sharding.placement import place_operands
from neuralqx.jax.sharding.placement import place_shared
from neuralqx.optimizer import identity_preconditioner
from neuralqx.profile._instrumentation import instrument


def place_optimizer_state(state, history):
    """Keep parameter-shaped optimizer slots on their owners and share counters.

    Match complete parameter subtrees, including their structure and every
    shape. A factored accumulator need not have the shape of any parameter.
    Never call a user-supplied optimizer initializer a second time.
    """
    layout = getattr(state, "_replica_layout", None) or getattr(
        state, "_operator_layout", None
    )
    if layout is None:
        return history
    if getattr(state, "_operator_layout", None) is not None:
        return place_operands(history, layout)
    parameters, tree = jax.tree.flatten(state.parameters)
    if not any(
        isinstance(p, jax.Array)
        and not isinstance(p, jax.core.Tracer)
        and not p.sharding.is_fully_replicated
        for p in parameters
    ):
        return place_shared(history, layout)

    slots, structure = jax.tree.flatten(history)

    def align(node, start):
        if node == tree:
            values = slots[start : start + node.num_leaves]
            if all(
                hasattr(v, "shape") and v.shape == getattr(p, "shape", None)
                for v, p in zip(values, parameters, strict=True)
            ):
                for i, (v, p) in enumerate(zip(values, parameters, strict=True), start):
                    if (
                        isinstance(p, jax.Array)
                        and not isinstance(p, jax.core.Tracer)
                        and not p.sharding.is_fully_replicated
                        and not isinstance(v, jax.core.Tracer)
                        and getattr(v, "sharding", None) != p.sharding
                    ):
                        slots[i] = place_global_array(jnp.asarray(v), p.sharding)
                return
        for child in node.children():
            align(child, start)
            start += child.num_leaves

    align(structure, 0)
    return place_shared(structure.unflatten(slots), layout)


@instrument("optimizer.cast_update", detail="developer", category="neuralqx.optimizer")
def cast_gradient_like_parameters(gradient: Any, parameters: Any) -> Any:
    """Cast an update/gradient pytree to parameter-compatible leaves."""

    def cast_leaf(update: Any, parameter: Any) -> Any:
        update_arr = jnp.asarray(update)
        parameter_arr = jnp.asarray(parameter)
        if not jnp.iscomplexobj(parameter_arr):
            update_arr = jnp.real(update_arr)
        if hasattr(parameter_arr, "dtype"):
            return update_arr.astype(parameter_arr.dtype)
        return update_arr

    return jax.tree_util.tree_map(cast_leaf, gradient, parameters)


@instrument("optimizer.update", detail="summary", category="neuralqx.optimizer")
def apply_optax_update(
    optimizer: Any,
    optimizer_state: Any,
    parameters: Any,
    gradient: Any,
    *,
    worker_layout=None,
) -> tuple[Any, Any]:
    """Apply one Optax-style update and return ``(new_state, new_parameters)``."""
    if worker_layout is not None:
        parameters, gradient = place_operands((parameters, gradient), worker_layout)
    return _apply_optax_update(optimizer.update, optimizer_state, parameters, gradient)


@partial(jax.jit, static_argnums=0)
def _apply_optax_update(
    update_fn: Any,
    optimizer_state: Any,
    parameters: Any,
    gradient: Any,
) -> tuple[Any, Any]:
    updates, optimizer_state = update_fn(gradient, optimizer_state, parameters)
    return optimizer_state, optax.apply_updates(parameters, updates)


def resolve_preconditioner(preconditioner: Any | None) -> Any:
    """Return the identity preconditioner when no preconditioner is supplied."""
    return identity_preconditioner if preconditioner is None else preconditioner


__all__ = [
    "apply_optax_update",
    "cast_gradient_like_parameters",
    "resolve_preconditioner",
]
