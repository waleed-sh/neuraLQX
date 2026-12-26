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


"""Operator-axis dispatch for computational local-estimator terms."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.jax.distributed.coordinator import plan_distributed_execution
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.jax.sharding.arrays import place_global_array
from neuralqx.jax.sharding.placement import place_operands
from neuralqx.jax.sharding.placement import place_operator
from neuralqx.jax.sharding.samples import place_sample_batch
from neuralqx.jax.streaming import apply_batched
from neuralqx.jax.streaming.connections import padded_log_values
from neuralqx.operator import ComputationalOperator
from neuralqx.operator._policy import resolve_streaming_policy
from neuralqx.profile._instrumentation import instrument
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.typing import DistributedPhase
from neuralqx.utils.typing import DistributedPlan
from neuralqx.utils.typing import DistributedWorkload

from .tensor_values import has_tensor_workers
from .tensor_values import tensor_term_values
from .tensor_values import term_connections


@partial(jax.jit, static_argnames=("apply", "mesh", "sample_axis", "chunk_size"))
def _operator_reference_logs(
    apply, variables, states, *, mesh, sample_axis, chunk_size
):
    """Chunk reference states within their work partition, preserving tensor layout."""
    layout = (
        None if sample_axis is None else NamedSharding(mesh, PartitionSpec(sample_axis))
    )
    return apply_batched(apply, variables, states, chunk_size=chunk_size, layout=layout)


@instrument(
    "operators.sharded_dispatch", detail="detailed", category="neuralqx.operator"
)
def sharded_operator_term_values(
    apply_variables: Any,
    variables: Any,
    terms: tuple[Any, ...],
    states_2d: jax.Array,
    *,
    chunk_size: int | None,
    enabled: bool | None,
    operator_streaming: bool | None,
    operator_streaming_chunk_size: int | None,
    profile_indices: tuple[int, ...] | None = None,
) -> jax.Array | None:
    """Compute local values for computational terms on the operator mesh.

    Each operator worker constructs the connected states of its assigned terms.
    Their weighted wavefunction ratios contribute to the per-sample local value.

    Terms with different ``max_conn_size`` can share a dispatch. Operator-only
    workers reduce their assigned rows independently. On a tensor mesh,
    equally wide terms are scheduled together so the network can evaluate
    all workers' targets in one global operation. The final round of each
    group can have zero-weight slots.

    profile_indices supplies original flattened term positions for compiled
    branch names after partitioning. None uses the positions in terms.

    ``None`` is returned when the fast path is not applicable, allowing callers
    to fall back to a generic host-dispatched implementation.
    """
    if enabled is False:
        return None
    if not terms:
        raise NeuralqxValueError(
            "Operator-term buckets must contain at least one term."
        )
    if not all(isinstance(term.operator, ComputationalOperator) for term in terms):
        return None

    states = jnp.asarray(states_2d)
    plan = plan_distributed_execution(
        DistributedPhase.OPERATOR_LOCAL_VALUES,
        DistributedWorkload.operator_local_values(
            operator_costs=tuple(int(term.operator.max_conn_size) for term in terms),
            sample_count=int(states.shape[0]),
            enabled=enabled,
        ),
    )
    if plan is None:
        return None

    common_dtype = _operator_term_bucket_dtype(terms)
    stream, resolved_chunk_size = resolve_streaming_policy(
        use_streaming=operator_streaming,
        chunk_size=operator_streaming_chunk_size,
    )

    shared = NamedSharding(plan.mesh, PartitionSpec())
    operators = tuple(place_operator(t.operator, shared) for t in terms)
    variables, coefficients = place_operands(
        (variables, tuple(t.coefficient for t in terms)), shared
    )
    work_states = _place_states(states, plan)
    if any(not bool(getattr(term.operator, "is_diagonal", False)) for term in terms):
        logpsi_states = work_states
        if plan.uses_sample_axis and (
            has_tensor_workers(plan.mesh)
            or chunk_size is None
            or len(states) <= chunk_size
        ):
            logpsi_states = place_sample_batch(states)
        logpsi = _operator_reference_logs(
            apply_variables,
            variables,
            logpsi_states,
            mesh=plan.mesh,
            sample_axis=plan.sample_axis if plan.uses_sample_axis else None,
            chunk_size=chunk_size,
        )
        common_dtype = jnp.result_type(common_dtype, logpsi.dtype)
    else:
        logpsi = jnp.zeros((states.shape[0],), dtype=common_dtype, device=shared)
    logpsi = _place_logpsi(logpsi.astype(common_dtype), plan)
    tensor = has_tensor_workers(plan.mesh)
    evaluate = tensor_term_values if tensor else _mapped_term_values
    return evaluate(
        apply_variables,
        variables,
        work_states,
        logpsi,
        operators,
        coefficients,
        mesh=plan.mesh,
        operator_axis=plan.operator_axis,
        sample_axis=plan.sample_axis if plan.uses_sample_axis else None,
        chunk_size=chunk_size,
        stream=stream,
        connection_chunk_size=resolved_chunk_size,
        squared=False,
        profile_indices=profile_indices,
        **({} if tensor else {"indices": _place_term_indices(plan)}),
    )


@partial(
    jax.jit,
    static_argnames=(
        "apply_variables",
        "mesh",
        "operator_axis",
        "sample_axis",
        "chunk_size",
        "stream",
        "connection_chunk_size",
        "squared",
        "profile_indices",
    ),
)
def _mapped_term_values(
    apply_variables,
    variables,
    states,
    logs,
    operators,
    coefficients,
    *,
    indices,
    mesh,
    operator_axis,
    sample_axis,
    chunk_size,
    stream,
    connection_chunk_size,
    squared,
    profile_indices=None,
):
    """Compile the whole work map once per layout and operator structure.

    Slot assignments, operator leaves and coefficients remain dynamic. Construct
    the branches inside the trace so eager calls reuse the same executable.
    """
    axes = (operator_axis,) if sample_axis is None else (operator_axis, sample_axis)

    def local(params, batch, source, ops, weights, slots):
        # A different branch or tile count can run on every shard. Reduce
        # shared cotangents only outside that divergent control flow.
        batch, source = varying_over((batch, source), operator_axis)
        params, ops, weights = varying_over((params, ops, weights), axes)
        zero = jnp.zeros_like(source.real if squared else source)

        def branch(index, op):
            evaluate = _operator_term_branch(
                op,
                weights[index],
                term_index=index if profile_indices is None else profile_indices[index],
                apply_variables=apply_variables,
                matrix_element_dtype=source.dtype,
                stream=stream,
                chunk_size=connection_chunk_size,
                model_chunk_size=chunk_size,
            )

            def action(variables):
                values = evaluate(batch, source, variables)
                return jnp.abs(values) ** 2 if squared else values

            return action

        branches = (*(branch(i, op) for i, op in enumerate(ops)), lambda _: zero)

        def step(total, index):
            return total + jax.lax.switch(index, branches, params), None

        # Accumulate one vector per worker, even with many scheduled slots.
        total, _ = jax.lax.scan(step, zero, slots)
        return jax.lax.psum(total, operator_axis)

    return shard_map(
        local,
        mesh=mesh,
        in_specs=(
            PartitionSpec(),
            PartitionSpec(sample_axis),
            PartitionSpec(sample_axis),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(operator_axis),
        ),
        out_specs=PartitionSpec(sample_axis),
    )(variables, states, logs, operators, coefficients, indices)


def _scheduled_operator_term_indices(
    terms: tuple[Any, ...],
    partitions: int,
) -> jax.Array:
    """Compatibility wrapper for the operator-term scheduler."""
    from neuralqx.jax.distributed.scheduling import schedule_balanced_slots

    costs = tuple(int(term.operator.max_conn_size) for term in terms)
    return schedule_balanced_slots(costs, partitions)


def _place_term_indices(plan: DistributedPlan) -> jax.Array:
    sharding = NamedSharding(plan.mesh, PartitionSpec(plan.operator_axis))
    if getattr(plan.term_indices, "sharding", None) == sharding:
        return plan.term_indices
    return place_global_array(plan.term_indices, sharding)


def _place_states(states: jax.Array, plan: DistributedPlan) -> jax.Array:
    if not plan.uses_sample_axis:
        return place_operands(states, NamedSharding(plan.mesh, PartitionSpec()))
    assert plan.sample_axis is not None
    sharding = NamedSharding(plan.mesh, PartitionSpec(plan.sample_axis, None))
    return place_global_array(states, sharding)


def _place_logpsi(logpsi: jax.Array, plan: DistributedPlan) -> jax.Array:
    if not plan.uses_sample_axis:
        return logpsi
    assert plan.sample_axis is not None
    sharding = NamedSharding(plan.mesh, PartitionSpec(plan.sample_axis))
    return place_global_array(logpsi, sharding)


def _operator_term_branch(
    operator: Any,
    coefficient: Any,
    *,
    term_index: int = 0,
    apply_variables: Any,
    matrix_element_dtype: jnp.dtype,
    stream: bool,
    chunk_size: int | None,
    model_chunk_size: int | None,
):
    """Build one same-shape operator branch for sharded term dispatch."""

    def branch(states_2d, logpsi, variables):
        with jax.named_scope(f"operator[{term_index}]/{type(operator).__name__}"):
            x_primes, mels = term_connections(
                operator, states_2d, stream=stream, chunk_size=chunk_size
            )
            mels = jnp.asarray(mels, dtype=matrix_element_dtype) * jnp.asarray(
                coefficient, dtype=matrix_element_dtype
            )
            if bool(getattr(operator, "is_diagonal", False)):
                return jnp.sum(mels, axis=-1)
            logpsi_connected = padded_log_values(
                apply_variables,
                variables,
                states_2d,
                x_primes,
                mels,
                chunk_size=model_chunk_size,
            )
            ratios = jnp.exp(
                jnp.where(mels != 0, logpsi_connected - logpsi[:, None], 0)
            )
            contrib_dtype = jnp.result_type(mels, ratios)
            contrib = jnp.where(
                mels != 0,
                mels.astype(contrib_dtype) * ratios.astype(contrib_dtype),
                jnp.zeros_like(ratios, dtype=contrib_dtype),
            )
            return jnp.sum(contrib, axis=-1)

    return branch


def _operator_term_bucket_dtype(terms: tuple[Any, ...]) -> jnp.dtype:
    dtype = jnp.result_type(terms[0].operator.dtype, terms[0].coefficient)
    for term in terms[1:]:
        dtype = jnp.result_type(dtype, term.operator.dtype, term.coefficient)
    return jnp.dtype(dtype)


__all__ = ["sharded_operator_term_values"]
