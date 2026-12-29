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


"""JAX kernels for variational local estimators."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.config import config
from neuralqx.jax.sharding.operators.dispatch import sharded_operator_term_values
from neuralqx.jax.sharding.operators.tensor_values import has_tensor_workers
from neuralqx.jax.sharding.placement import place_operands
from neuralqx.jax.sharding.placement import place_operator
from neuralqx.jax.sharding.placement import replica_layout
from neuralqx.jax.streaming import apply_batched
from neuralqx.jax.streaming import apply_connected
from neuralqx.jax.streaming.connections import padded_log_values
from neuralqx.jax.tensor_parallel import network_sharding_enabled
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import Squared
from neuralqx.operator._connect import streamed_connected_components
from neuralqx.operator._policy import resolve_streaming_policy
from neuralqx.operator.computational import estimator_operator
from neuralqx.profile._instrumentation import enabled as profiling_enabled
from neuralqx.profile._instrumentation import instrument
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.vqs.estimators.operators import OperatorTerm

from .sharded import model_work_layout
from .utils import flatten_samples
from .utils import host_operator_term_values
from .utils import is_computational_operator
from .utils import restore_sample_values


@partial(jax.jit, static_argnames=("apply_variables", "chunk_size", "local"))
def local_values_from_connections(
    apply_variables: Any,
    variables: Any,
    samples_2d: jax.Array,
    x_primes: Any,
    mels: Any,
    *,
    chunk_size: int | None,
    local: bool | None = None,
) -> jax.Array:
    """Compute row estimators, skipping inactive model tiles on local inputs.

    A row is the weighted sum of target-to-source amplitude ratios. Padded
    targets need not be valid configurations. By default selection runs on
    single-device backends and inside manual work shards. Set `local=True`
    for a batch known to occupy one device of a larger mesh.
    """
    xp = jnp.asarray(x_primes)
    mel = jnp.asarray(mels)
    if xp.ndim != 3:
        xp = xp.reshape((samples_2d.shape[0], -1, samples_2d.shape[-1]))
        mel = mel.reshape(xp.shape[:-1])
    if xp.shape[0] != samples_2d.shape[0]:
        raise NeuralqxValueError("Connected-state batch and sample batch disagree.")

    with jax.named_scope("model.reference"):
        logpsi = apply_batched(
            apply_variables, variables, samples_2d, chunk_size=chunk_size
        )
    with jax.named_scope("model.connected"):
        logpsi_connected = padded_log_values(
            apply_variables,
            variables,
            samples_2d,
            xp,
            mel,
            chunk_size=chunk_size,
            local=local,
        )
    ratios = jnp.exp(jnp.where(mel != 0, logpsi_connected - logpsi[:, None], 0))
    contrib_dtype = jnp.result_type(mel, ratios)
    contrib = jnp.where(
        mel != 0,
        mel.astype(contrib_dtype) * ratios.astype(contrib_dtype),
        jnp.zeros_like(ratios, dtype=contrib_dtype),
    )
    return jnp.sum(contrib, axis=-1)


def compact_connections(
    x_primes: Any, mels: Any
) -> tuple[jax.Array, jax.Array, jax.Array] | None:
    """Materialize a smaller eager triple for callers that require one.

    Its shape depends on a host count. Traced, small and dense inputs return
    `None`. Ordinary local estimators keep the rectangular representation
    and select active connections within the compiled model evaluation.
    """
    mel = jnp.asarray(mels)
    if isinstance(mel, jax.core.Tracer) or mel.size < 512:
        return None
    count = int(jnp.count_nonzero(mel))
    capacity = 1 << (max(count, 1) - 1).bit_length()
    if capacity >= mel.size:
        return None
    return _materialize_connections(
        jnp.asarray(x_primes), mel, count, capacity=capacity
    )


@partial(jax.jit, static_argnames=("capacity",))
def _materialize_connections(x_primes, mel, count, *, capacity):
    indices = jnp.nonzero(mel.reshape(-1) != 0, size=capacity, fill_value=0)[0]
    xp = jnp.asarray(x_primes).reshape((-1, x_primes.shape[-1]))[indices]
    values = jnp.where(jnp.arange(capacity) < count, mel.reshape(-1)[indices], 0)
    return xp, values, indices // mel.shape[-1]


@partial(jax.jit, static_argnames=("apply_variables", "chunk_size"))
def local_values_from_compact_connections(
    apply_variables: Any,
    variables: Any,
    samples_2d: jax.Array,
    connected: jax.Array,
    mels: jax.Array,
    owners: jax.Array,
    *,
    chunk_size: int | None,
) -> jax.Array:
    """Apply the model only to packed connections, then sum by source row."""
    connected = jnp.where((mels != 0)[:, None], connected, samples_2d[owners])
    with jax.named_scope("model.reference"):
        logpsi = apply_batched(
            apply_variables, variables, samples_2d, chunk_size=chunk_size
        )
    with jax.named_scope("model.connected"):
        connected_logpsi = apply_connected(
            apply_variables,
            variables,
            samples_2d,
            connected,
            owners,
            chunk_size=chunk_size,
        )
    delta = jnp.where(mels != 0, connected_logpsi - logpsi[owners], 0)
    contributions = mels * jnp.exp(delta)
    return (
        jnp.zeros((len(samples_2d),), dtype=contributions.dtype)
        .at[owners]
        .add(contributions)
    )


@partial(jax.jit, static_argnames=("apply_variables", "chunk_size", "layout"))
def _sharded_local_values_from_connections(
    apply_variables, variables, samples, connected, mels, owners, *, chunk_size, layout
):
    from jax.sharding import PartitionSpec as P
    from neuralqx.jax.shard_map import shard_map
    from neuralqx.jax.shard_map import varying_over

    axis = layout.spec[0]
    axes = axis if isinstance(axis, tuple) else (axis,)

    def local(variables, samples, connected, mels, owners):
        if owners is None:
            # Work shards can select different tiles. Delay summation of
            # replicated parameter cotangents until after local control flow.
            return local_values_from_connections(
                apply_variables,
                varying_over(variables, axes),
                samples,
                connected,
                mels,
                chunk_size=chunk_size,
                local=False if has_tensor_workers(layout.mesh) else None,
            )
        index = 0
        for name in axes:
            index = index * layout.mesh.shape[name] + jax.lax.axis_index(name)
        return local_values_from_compact_connections(
            apply_variables,
            variables,
            samples,
            connected,
            mels,
            owners - index * len(samples),
            chunk_size=chunk_size,
        )

    mapped = shard_map(
        local,
        mesh=layout.mesh,
        in_specs=(P(), P(axis), P(axis), P(axis), None if owners is None else P(axis)),
        out_specs=P(axis),
    )
    return mapped(variables, samples, connected, mels, owners)


@partial(jax.jit, static_argnames=("apply_variables", "chunk_size"))
def local_values_from_operator_terms(
    apply_variables: Any,
    variables: Any,
    samples_2d: jax.Array,
    x_primes_terms: Any,
    mels_terms: Any,
    *,
    chunk_size: int | None,
) -> jax.Array:
    """Compute summed local values from a stacked operator-term axis."""
    return local_values_from_operator_term_buckets(
        apply_variables,
        variables,
        samples_2d,
        (x_primes_terms,),
        (mels_terms,),
        chunk_size=chunk_size,
    )


@partial(
    jax.jit,
    static_argnames=("apply_variables", "chunk_size", "layout", "shard_terms"),
)
def local_values_from_operator_term_buckets(
    apply_variables: Any,
    variables: Any,
    samples_2d: jax.Array,
    x_primes_buckets: tuple[Any, ...],
    mels_buckets: tuple[Any, ...],
    *,
    chunk_size: int | None,
    layout=None,
    shard_terms=False,
) -> jax.Array:
    """Compute local values for same-size term buckets sharing base log-amplitudes."""
    if layout is None:
        return _evaluate_term_buckets(
            apply_variables,
            variables,
            samples_2d,
            x_primes_buckets,
            mels_buckets,
            chunk_size,
        )

    from jax.sharding import PartitionSpec as P
    from neuralqx.jax.shard_map import shard_map
    from neuralqx.jax.shard_map import varying_over

    # Stacked connections are (term, sample, slot, site). Flattening before
    # partitioning turns a chunked model call into a scan of the global batch.
    axis = layout.spec[0]
    sample_spec = P() if shard_terms else P(axis)
    bucket_spec = P(axis) if shard_terms else P(None, axis)

    def local(params, batch, targets, weights):
        params = varying_over(params, axis)
        if shard_terms:
            batch = varying_over(batch, axis)
        values = _evaluate_term_buckets(
            apply_variables,
            params,
            batch,
            targets,
            weights,
            chunk_size,
            local=False if has_tensor_workers(layout.mesh) else None,
        )
        return jax.lax.psum(values, axis) if shard_terms else values

    return shard_map(
        local,
        mesh=layout.mesh,
        in_specs=(P(), sample_spec, bucket_spec, bucket_spec),
        out_specs=sample_spec,
    )(variables, samples_2d, x_primes_buckets, mels_buckets)


def _evaluate_term_buckets(
    apply_variables,
    variables,
    samples_2d,
    x_primes_buckets,
    mels_buckets,
    chunk_size,
    *,
    local=None,
):
    logpsi = apply_batched(
        apply_variables,
        variables,
        samples_2d,
        chunk_size=chunk_size,
    )
    total = None
    for xp, mel in zip(x_primes_buckets, mels_buckets, strict=True):
        values = _local_values_from_operator_terms_with_logpsi(
            apply_variables,
            variables,
            samples_2d,
            logpsi,
            xp,
            mel,
            chunk_size=chunk_size,
            local=local,
        )
        total = values if total is None else total + values
    assert total is not None
    return total


def _local_values_from_operator_terms_with_logpsi(
    apply_variables: Any,
    variables: Any,
    samples_2d: jax.Array,
    logpsi: jax.Array,
    x_primes_terms: Any,
    mels_terms: Any,
    *,
    chunk_size: int | None,
    local: bool | None = None,
) -> jax.Array:
    """Compute one same-size operator-term bucket with precomputed base values."""
    with jax.named_scope("operators.shared_connected_evaluation"):
        xp = jnp.asarray(x_primes_terms)
        mel = jnp.asarray(mels_terms)
        if xp.ndim != 4:
            xp = xp.reshape(
                (xp.shape[0], samples_2d.shape[0], -1, samples_2d.shape[-1])
            )
            mel = mel.reshape(xp.shape[:-1])
        if xp.shape[1] != samples_2d.shape[0]:
            raise NeuralqxValueError(
                "Operator-term connections and sample batch disagree."
            )

        logpsi_connected = padded_log_values(
            apply_variables,
            variables,
            samples_2d,
            xp,
            mel,
            chunk_size=chunk_size,
            local=local,
        )
        ratios = jnp.exp(
            jnp.where(mel != 0, logpsi_connected - logpsi[None, :, None], 0)
        )
        contrib_dtype = jnp.result_type(mel, ratios)
        contrib = jnp.where(
            mel != 0,
            mel.astype(contrib_dtype) * ratios.astype(contrib_dtype),
            jnp.zeros_like(ratios, dtype=contrib_dtype),
        )
        return jnp.sum(jnp.sum(contrib, axis=-1), axis=0)


def _can_fuse_terms(terms, samples, operator_sharding):
    """Keep custom, staged and independently placed operators on their public path."""
    if (
        jax.device_count() == 1
        or isinstance(samples, jax.core.Tracer)
        or len(samples.devices()) == 1
        or profiling_enabled()
        or (
            config.get("operator_sharding_enabled")
            if operator_sharding is None
            else operator_sharding
        )
    ):
        return False
    for term in terms:
        cls = type(term.operator)
        if (
            cls.get_conn_padded is not ComputationalOperator.get_conn_padded
            or cls._get_conn_padded_direct
            is not ComputationalOperator._get_conn_padded_direct
        ):
            return False
        for leaf in jax.tree.leaves((term.operator, term.coefficient)):
            if isinstance(leaf, jax.core.Tracer) or (
                isinstance(leaf, jax.Array)
                and leaf.committed
                and (
                    not leaf.sharding.is_fully_replicated
                    or leaf.devices() != samples.devices()
                )
            ):
                return False
    return True


@partial(
    jax.jit,
    static_argnames=(
        "apply_variables",
        "layout",
        "chunk_size",
        "stream",
        "connection_chunk",
    ),
)
def _compiled_term_values(
    apply_variables,
    variables,
    samples,
    operators,
    coefficients,
    *,
    layout,
    chunk_size,
    stream,
    connection_chunk,
):
    """Generate and consume connection buckets in one executable per sample layout."""
    from jax.sharding import PartitionSpec as P
    from neuralqx.jax.shard_map import shard_map
    from neuralqx.jax.shard_map import varying_over

    def evaluate(params, batch, ops, weights):
        if layout is not None:
            params = varying_over(params, layout.spec[0])
        # Reuse the same diagonal handling, shape checks, promotion and
        # bucketing as the public path. All operator leaves and coefficients
        # are dynamic operands. No full-size connections cross a jit boundary.
        return host_operator_term_values(
            apply_variables,
            params,
            tuple(OperatorTerm(op, w) for op, w in zip(ops, weights, strict=True)),
            batch,
            chunk_size=chunk_size,
            operator_sharding=False,
            operator_streaming=stream,
            operator_streaming_chunk_size=connection_chunk,
        )

    if layout is not None:
        spec = P(layout.spec[0])
        evaluate = shard_map(
            evaluate, mesh=layout.mesh, in_specs=(P(), spec, P(), P()), out_specs=spec
        )
    return evaluate(variables, samples, operators, coefficients)


@instrument("operators.local_values", detail="detailed", category="neuralqx.operator")
def discrete_operator_terms_local_values(
    apply_variables: Any,
    variables: Any,
    samples: Any,
    terms: tuple[OperatorTerm, ...],
    *,
    chunk_size: int | None,
    operator_sharding: bool | None,
    operator_streaming: bool | None,
    operator_streaming_chunk_size: int | None,
    layout_variables=None,
) -> jax.Array:
    """Local values for a flattened sequence of discrete operator terms."""
    flat, sample_shape = flatten_samples(samples, terms[0].operator.hilbert.size)
    device_total = None
    fallback_terms = []
    computational_terms = tuple(
        term for term in terms if is_computational_operator(term.operator)
    )
    generic_terms = tuple(
        term for term in terms if not is_computational_operator(term.operator)
    )
    term_positions = {id(term): index for index, term in enumerate(terms)}
    if computational_terms:
        device_values = sharded_operator_term_values(
            apply_variables,
            variables,
            computational_terms,
            flat,
            chunk_size=chunk_size,
            enabled=operator_sharding,
            operator_streaming=operator_streaming,
            operator_streaming_chunk_size=operator_streaming_chunk_size,
            profile_indices=tuple(
                term_positions[id(term)] for term in computational_terms
            ),
        )
        if (
            device_values is None
            and not generic_terms
            and _can_fuse_terms(computational_terms, flat, operator_sharding)
        ):
            placed = variables if layout_variables is None else layout_variables
            layout = model_work_layout(flat, placed)
            if layout is not None or (
                network_sharding_enabled() and flat.sharding.is_fully_replicated
            ):
                stream, connection_chunk = resolve_streaming_policy(
                    use_streaming=operator_streaming,
                    chunk_size=operator_streaming_chunk_size,
                )
                shared = replica_layout()
                operators = tuple(
                    place_operator(t.operator, shared) for t in computational_terms
                )
                coefficients = place_operands(
                    tuple(term.coefficient for term in computational_terms), shared
                )
                device_values = _compiled_term_values(
                    apply_variables,
                    variables,
                    flat,
                    operators,
                    coefficients,
                    layout=layout,
                    chunk_size=chunk_size,
                    stream=stream,
                    connection_chunk=connection_chunk,
                )
        if device_values is None:
            fallback_terms.extend(computational_terms)
        else:
            device_total = device_values
    fallback_terms.extend(generic_terms)

    fallback_total = host_operator_term_values(
        apply_variables,
        variables,
        tuple(fallback_terms),
        flat,
        chunk_size=chunk_size,
        operator_sharding=operator_sharding,
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
        profile_indices=tuple(term_positions[id(term)] for term in fallback_terms),
        layout_variables=layout_variables,
    )
    values = fallback_total
    if device_total is not None:
        values = device_total if values is None else values + device_total
    assert values is not None
    return restore_sample_values(values, sample_shape)


@instrument("operator.local_values", detail="detailed", category="neuralqx.operator")
def discrete_operator_local_values(
    apply_variables: Any,
    variables: Any,
    samples: Any,
    operator: DiscreteOperator,
    *,
    chunk_size: int | None,
    operator_streaming: bool | None,
    operator_streaming_chunk_size: int | None,
    layout_variables=None,
) -> jax.Array:
    """Local values for a neuraLQX discrete algorithmic operator."""
    flat, sample_shape = flatten_samples(samples, operator.hilbert.size)
    x_primes, mels, owners = prepare_discrete_connections(
        operator,
        flat,
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
    )
    layout = model_work_layout(
        flat, variables if layout_variables is None else layout_variables
    )
    if layout is not None:
        values = _sharded_local_values_from_connections(
            apply_variables,
            variables,
            flat,
            x_primes,
            mels,
            owners,
            chunk_size=chunk_size,
            layout=layout,
        )
    elif owners is not None:
        values = local_values_from_compact_connections(
            apply_variables,
            variables,
            flat,
            x_primes,
            mels,
            owners,
            chunk_size=chunk_size,
        )
    else:
        values = local_values_from_connections(
            apply_variables,
            variables,
            flat,
            x_primes,
            mels,
            chunk_size=chunk_size,
            local=_local_targets(flat),
        )
    return restore_sample_values(values, sample_shape)


def _local_targets(samples):
    # On a mixed work/tensor mesh, a global permutation would gather states
    # across workers and a local predicate could diverge around collectives.
    if isinstance(samples, jax.core.Tracer):
        return jax.device_count() == 1
    return len(samples.devices()) == 1


@instrument("operator.connectivity", detail="detailed", category="neuralqx.operator")
def prepare_discrete_connections(
    operator, flat, *, operator_streaming, operator_streaming_chunk_size
):
    """Prepare native sparse triples or preserve the operator's padded rows.

    Only operators offering native variable-length connectivity may need to
    agree on a common capacity across ranks.
    """
    from .sharded import prepare_parallel_compact
    from .sharded import prepare_sharded_connections

    operator = estimator_operator(operator)
    if not operator_streaming and operator_streaming_chunk_size is None:
        packed = prepare_parallel_compact(operator, flat)
        if packed is not None:
            return packed
    packed = prepare_sharded_connections(
        operator,
        flat,
        partial(_prepare_local_connections, local=True),
        padded_only=(
            getattr(operator, "get_conn_compact", None) is None
            or bool(operator_streaming)
            or operator_streaming_chunk_size is not None
        ),
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
    )
    if packed is not None:
        return packed
    # A fallback consumer with one local batch cannot use a second mesh
    # introduced by the public streaming API. The distributed term planner
    # has already had the opportunity to split independent operators.
    local = (
        jax.device_count() > 1
        and not isinstance(flat, jax.core.Tracer)
        and isinstance(flat, jax.Array)
        and isinstance(flat.sharding, jax.sharding.SingleDeviceSharding)
        and isinstance(operator, ComputationalOperator)
        and type(operator).get_conn_padded is ComputationalOperator.get_conn_padded
    )
    return _prepare_local_connections(
        operator,
        flat,
        local=local,
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
    )


@instrument(
    "operator.local_connectivity", detail="developer", category="neuralqx.operator"
)
def _prepare_local_connections(
    operator, flat, *, operator_streaming, operator_streaming_chunk_size, local=False
):
    compact = getattr(operator, "get_conn_compact", None)
    packed = (
        compact(flat)
        if compact is not None
        and not operator_streaming
        and operator_streaming_chunk_size is None
        else None
    )
    if packed is not None:
        return packed
    local_stream = False
    if local and is_computational_operator(operator):
        local_stream, local_chunk_size = resolve_streaming_policy(
            use_streaming=operator_streaming,
            chunk_size=operator_streaming_chunk_size,
        )
    if local_stream:
        # This batch and operator already belong to one sample shard. The
        # public streaming entry point would place the batch on the global
        # mesh again, conflicting with the operator's single-device arrays.
        x_primes, mels = streamed_connected_components(
            operator, flat, chunk_size=local_chunk_size
        )
    else:
        x_primes, mels = operator.get_conn_padded(
            flat,
            use_streaming=operator_streaming,
            chunk_size=operator_streaming_chunk_size,
        )
    return x_primes, mels, None


def squared_operator_local_values(
    apply_variables: Any,
    variables: Any,
    samples: Any,
    operator: Squared,
    *,
    chunk_size: int | None,
    operator_streaming: bool | None,
    operator_streaming_chunk_size: int | None,
    layout_variables=None,
) -> jax.Array:
    """Local values for the semantic ``A.adjoint @ A`` wrapper."""
    parent = operator.operator
    if not isinstance(parent, DiscreteOperator):
        raise NeuralqxTypeError(
            "Squared currently requires a discrete parent operator."
        )
    parent_values = discrete_operator_local_values(
        apply_variables,
        variables,
        samples,
        parent,
        chunk_size=chunk_size,
        layout_variables=layout_variables,
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
    )
    return jnp.abs(parent_values) ** 2


__all__ = [
    "discrete_operator_local_values",
    "discrete_operator_terms_local_values",
    "local_values_from_connections",
    "local_values_from_operator_term_buckets",
    "local_values_from_operator_terms",
    "squared_operator_local_values",
]
