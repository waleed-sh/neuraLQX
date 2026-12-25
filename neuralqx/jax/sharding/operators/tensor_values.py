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


"""Local operator actions with synchronized tensor-parallel model evaluations."""

from functools import partial

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.jax.streaming import stream_flattened_kernel
from neuralqx.jax.streaming.connections import padded_log_values
from neuralqx.jax.tensor_parallel import tensor_axis_name


def has_tensor_workers(mesh):
    """Return whether the operator mesh also partitions the network."""
    return mesh.shape.get(tensor_axis_name(), 1) > 1


def term_connections(operator, states, *, stream, chunk_size):
    """Construct one operator's rows on its assigned worker."""
    if stream:
        return stream_flattened_kernel(
            operator._get_conn_padded_batch_kernel,
            states,
            chunk_size=chunk_size,
            max_conn_size=int(operator.max_conn_size),
            matrix_element_dtype=operator.dtype,
        )
    return operator._get_conn_padded_batch_kernel(states)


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
def tensor_term_values(
    apply_variables,
    variables,
    states,
    logs,
    operators,
    coefficients,
    *,
    mesh,
    operator_axis,
    sample_axis,
    chunk_size,
    stream,
    connection_chunk_size,
    squared,
    profile_indices=None,
):
    """Reduce independent actions with at most one term per worker in flight.

    Each operator worker generates its own connections. Tensor groups agree
    on a common tile count before model evaluation so that all participants
    encounter the same collectives, including workers with a padding slot.
    """
    groups = {}
    for index, operator in enumerate(operators):
        key = (bool(operator.is_diagonal), int(operator.max_conn_size))
        groups.setdefault(key, []).append(index)

    workers = mesh.shape[operator_axis]
    work_axes = (
        (operator_axis,) if sample_axis is None else (operator_axis, sample_axis)
    )
    weights_dtype = jnp.result_type(
        logs, *coefficients, *(op.dtype for op in operators)
    )
    sample_layout = NamedSharding(mesh, P(sample_axis))
    logs = jax.lax.with_sharding_constraint(logs, sample_layout)
    states = jax.lax.with_sharding_constraint(states, sample_layout)
    total = jnp.zeros_like(logs, dtype=weights_dtype)
    if squared:
        total = total.real

    def worker_value(x):
        # A constant matrix element and a sample-dependent element must have
        # identical manual-axis types at the boundary of the connectivity switch.
        abstract = jax.typeof(x)
        varying = abstract.mat.varying if hasattr(abstract, "mat") else abstract.vma
        missing = tuple(axis for axis in work_axes if axis not in varying)
        return varying_over(x, missing) if missing else x

    def add_group(total, diagonal, width, indices):
        group_ops = tuple(operators[i] for i in indices)
        group_weights = tuple(coefficients[i] for i in indices)

        def branch(index, op, coefficient):
            name = index if profile_indices is None else profile_indices[index]

            def rows(batch):
                with jax.named_scope(f"operator[{name}]/{type(op).__name__}"):
                    xp, mel = term_connections(
                        op, batch, stream=stream, chunk_size=connection_chunk_size
                    )
                    return worker_value(xp), worker_value(
                        mel.astype(weights_dtype) * coefficient
                    )

            return rows

        def padding(batch):
            targets = jnp.broadcast_to(
                batch[:, None, :], (len(batch), width, batch.shape[-1])
            )
            return worker_value(targets), worker_value(
                jnp.zeros((len(batch), width), dtype=weights_dtype)
            )

        def select(slot, batch, ops, scales):
            # Bind the row kernels here. Closing over global arrays would
            # carry their Auto mesh inside a fully manual shard_map.
            branches = (*map(branch, indices, ops, scales), padding)
            xp, mel = jax.lax.switch(slot[0], branches, batch)
            return xp[None], mel[None]

        # A tensor worker needs the whole configuration for an operator row.
        # Making the tensor axis manual here prevents the compiler from moving
        # a feature exchange into a branch entered by only some operators.
        connect = jax.shard_map(
            select,
            mesh=mesh,
            axis_names=set(mesh.axis_names),
            in_specs=(P(operator_axis), P(sample_axis), P(), P()),
            out_specs=(P(operator_axis, sample_axis), P(operator_axis, sample_axis)),
        )

        def action(params, batch, source, targets, weights):
            log_targets = padded_log_values(
                apply_variables,
                params,
                batch,
                targets,
                weights,
                chunk_size=chunk_size,
                cooperative=True,
            )
            delta = jnp.where(weights != 0, log_targets - source[:, None], 0)
            return jnp.sum(weights * jnp.exp(delta), axis=-1)

        def local_action(params, batch, source, targets, weights):
            # Keep tensor collectives in lockstep, including padding slots.
            # Only the work axes are manual, so a scan never gathers other
            # sample groups' connected states into this tensor group.
            params = varying_over(params, work_axes)
            batch, source = varying_over((batch, source), operator_axis)
            return action(params, batch, source, targets[0], weights[0])[None]

        if width > 1 or (chunk_size is not None and len(states) > chunk_size):
            spec = P(operator_axis, sample_axis)
            evaluate = shard_map(
                local_action,
                mesh=mesh,
                in_specs=(P(), P(sample_axis), P(sample_axis), spec, spec),
                out_specs=spec,
            )
        else:
            evaluate = jax.vmap(action, in_axes=(None, None, None, 0, 0))

        def step(accumulator, slot):
            targets, weights = connect(slot, states, group_ops, group_weights)
            actions = (
                weights.sum(-1)
                if diagonal
                else evaluate(variables, states, logs, targets, weights)
            )
            values = jnp.abs(actions) ** 2 if squared else actions
            return accumulator + values.sum(axis=0), None

        # Equal-width terms fill consecutive slots. A final incomplete round is
        # padded with zero matrix elements and uses the same model collective.
        n = len(indices)
        rounds = (n + workers - 1) // workers
        slots = jnp.minimum(jnp.arange(rounds * workers), n).reshape((rounds, workers))
        # Recompute one round on the backward pass instead of retaining the
        # network activations for every vertex and every connected state.
        total, _ = jax.lax.scan(jax.checkpoint(step), total, slots)
        return total

    for (diagonal, width), indices in groups.items():
        if width:
            total = add_group(total, diagonal, width, indices)
    return total
