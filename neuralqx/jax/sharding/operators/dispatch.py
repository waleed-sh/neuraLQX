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
    if (
        sample_axis is None
        or has_tensor_workers(mesh)
        or chunk_size is None
        or len(states) <= chunk_size
    ):
        return apply_batched(apply, variables, states, chunk_size=chunk_size)

    # A global scan with an unaligned last chunk can gather every sample on
    # every worker. Work on the rows already needed for each operator branch.
    spec = PartitionSpec(sample_axis)

    def reference(v, x):
        # The transpose must reduce the parameter tree once per work shard,
        # outside the chunk loop.
        return apply_batched(
            apply, varying_over(v, sample_axis), x, chunk_size=chunk_size
        )

    return shard_map(
        reference,
        mesh=mesh,
        in_specs=(PartitionSpec(), spec),
        out_specs=spec,
    )(variables, states)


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
        logpsi = jnp.zeros((states.shape[0],), dtype=common_dtype)
    logpsi = _place_logpsi(logpsi.astype(common_dtype), plan)
    states = work_states

    if has_tensor_workers(plan.mesh):
        return tensor_term_values(
            apply_variables,
            variables,
            states,
            logpsi,
            tuple(term.operator for term in terms),
            tuple(term.coefficient for term in terms),
            mesh=plan.mesh,
            operator_axis=plan.operator_axis,
            sample_axis=plan.sample_axis if plan.uses_sample_axis else None,
            chunk_size=chunk_size,
            stream=stream,
            connection_chunk_size=resolved_chunk_size,
            squared=False,
            profile_indices=profile_indices,
        )

    term_indices = _place_term_indices(plan)
    branches = tuple(
        _operator_term_branch(
            term,
            term_index=index if profile_indices is None else profile_indices[index],
            apply_variables=apply_variables,
            matrix_element_dtype=common_dtype,
            stream=stream,
            chunk_size=resolved_chunk_size,
            model_chunk_size=chunk_size,
        )
        for index, term in enumerate(terms)
    )
    branches = (
        *branches,
        _zero_operator_term_branch(),
    )

    def local_term_values(
        local_term_indices, local_states, local_logpsi, local_variables
    ):
        # Different workers select different branches. Establish local copies
        # before control flow so reverse mode reduces shared cotangents once.
        local_states, local_logpsi = varying_over(
            (local_states, local_logpsi), plan.operator_axis
        )
        # Sample workers may also execute different target tiles. The VJP
        # must sum shared parameter cotangents outside both levels of control
        # flow, where every participating worker reaches the same collective.
        axes = (plan.operator_axis,)
        if plan.uses_sample_axis:
            axes += (plan.sample_axis,)
        local_variables = varying_over(local_variables, axes)

        def one_term(index):
            return jax.lax.switch(
                index,
                branches,
                local_states,
                local_logpsi,
                local_variables,
            )

        return jax.lax.map(one_term, local_term_indices)

    state_spec, logpsi_spec, out_spec = _dispatch_specs(plan)
    mapped = shard_map(
        local_term_values,
        mesh=plan.mesh,
        in_specs=(
            PartitionSpec(plan.operator_axis),
            state_spec,
            logpsi_spec,
            PartitionSpec(),
        ),
        out_specs=out_spec,
    )
    term_values = mapped(term_indices, states, logpsi, variables)
    return jnp.sum(term_values, axis=0)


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
    return place_global_array(plan.term_indices, sharding)


def _place_states(states: jax.Array, plan: DistributedPlan) -> jax.Array:
    if not plan.uses_sample_axis:
        return states
    assert plan.sample_axis is not None
    sharding = NamedSharding(plan.mesh, PartitionSpec(plan.sample_axis, None))
    return place_global_array(states, sharding)


def _place_logpsi(logpsi: jax.Array, plan: DistributedPlan) -> jax.Array:
    if not plan.uses_sample_axis:
        return logpsi
    assert plan.sample_axis is not None
    sharding = NamedSharding(plan.mesh, PartitionSpec(plan.sample_axis))
    return place_global_array(logpsi, sharding)


def _dispatch_specs(
    plan: DistributedPlan,
) -> tuple[PartitionSpec, PartitionSpec, PartitionSpec]:
    if not plan.uses_sample_axis:
        return (
            PartitionSpec(None, None),
            PartitionSpec(None),
            PartitionSpec(plan.operator_axis, None),
        )
    assert plan.sample_axis is not None
    return (
        PartitionSpec(plan.sample_axis, None),
        PartitionSpec(plan.sample_axis),
        PartitionSpec(plan.operator_axis, plan.sample_axis),
    )


def _operator_term_branch(
    term: Any,
    *,
    term_index: int = 0,
    apply_variables: Any,
    matrix_element_dtype: jnp.dtype,
    stream: bool,
    chunk_size: int | None,
    model_chunk_size: int | None,
):
    """Build one same-shape operator branch for sharded term dispatch."""
    operator = term.operator
    coefficient = term.coefficient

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


def _zero_operator_term_branch():
    """Return a padding branch with zero local-value contribution."""

    def branch(states_2d, logpsi, variables):
        del states_2d, variables
        return jnp.zeros_like(logpsi)

    return branch


def _operator_term_bucket_dtype(terms: tuple[Any, ...]) -> jnp.dtype:
    dtype = jnp.result_type(terms[0].operator.dtype, terms[0].coefficient)
    for term in terms[1:]:
        dtype = jnp.result_type(dtype, term.operator.dtype, term.coefficient)
    return jnp.dtype(dtype)


__all__ = ["sharded_operator_term_values"]
