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


"""Covariance-force estimators for variational states."""

from __future__ import annotations

from functools import partial
from typing import Any

import jax.numpy as jnp
from plum import dispatch

import jax
from neuralqx.jax.differentiation import vjp as neuralqx_vjp
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.streaming import apply_batched
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import Squared
from neuralqx.operator.embedding import contains_residual
from neuralqx.operator.wrappers import PenaltyCost
from neuralqx.profile._instrumentation import instrument
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.vqs.estimators import LocalEstimatorOptions
from neuralqx.vqs.estimators import LocalEstimators
from neuralqx.vqs.estimators import Stats
from neuralqx.vqs.estimators import local_estimators
from neuralqx.vqs.estimators import statistics
from neuralqx.vqs.estimators.kernels import local_values_from_connections
from neuralqx.vqs.estimators.operators import discrete_linear_terms
from neuralqx.vqs.estimators.operators import is_operator_sequence
from neuralqx.vqs.estimators.operators import sequence_is_hermitian
from neuralqx.vqs.estimators.sharded import chunked_model_layout
from neuralqx.vqs.estimators.utils import flatten_samples

from .penalties import penalty_expect_and_forces


@instrument("gradient.covariance", detail="detailed", category="neuralqx.gradient")
def expect_and_forces(
    vstate: Any,
    operator: Any,
    **kwargs: Any,
) -> tuple[Stats, Any]:
    """Estimate expectation statistics and covariance forces."""
    if contains_residual(operator):
        raise NeuralqxValueError(
            "Embedded residuals require expect_and_grad, including the estimator derivative."
        )
    if getattr(vstate, "importance_sampling_enabled", False) and not isinstance(
        operator, PenaltyCost
    ):
        if not can_use_covariance(operator):
            raise NeuralqxValueError(
                "Covariance forces require a Hermitian linear estimator. Use expect_and_grad."
            )
        samples = kwargs.pop("samples", None)
        samples = vstate.samples if samples is None else samples
        estimates = local_estimators(vstate, operator, samples=samples, **kwargs)
        stats = estimates.to_stats()
        cotangent = jnp.conj(estimates.numerator - stats.mean * estimates.denominator)
        cotangent = cotangent / jnp.sum(estimates.denominator)
        return stats, forces_from_cotangent(vstate, samples, cotangent)
    if is_operator_sequence(operator):
        return _expect_and_forces_sequence(vstate, operator, dict(kwargs))
    return _expect_and_forces(vstate, operator, dict(kwargs))


def _expect_and_forces_sequence(
    vstate: Any,
    operator: Any,
    kwargs: dict[str, Any],
) -> tuple[Stats, Any]:
    if not sequence_is_hermitian(operator):
        raise NeuralqxValueError("Forces are only defined for Hermitian operators.")
    if not can_use_covariance(operator):
        raise NeuralqxValueError(
            "Covariance forces are not valid for Squared operators in a sequence. "
            "Use expect_and_grad to include the estimator's parameter derivative."
        )
    samples = kwargs.pop("samples", None)
    if samples is None:
        samples = vstate.samples
    options = LocalEstimatorOptions.resolve(vstate, **kwargs)
    estimators = local_estimators(vstate, operator, samples=samples, options=options)
    stats = estimators.to_stats()
    forces = forces_from_local_values(
        vstate, samples, estimators.data, stats=stats, chunk_size=options.chunk_size
    )
    return stats, forces


@dispatch
def _expect_and_forces(vstate: Any, operator: PenaltyCost, kwargs: dict[str, Any]):
    return penalty_expect_and_forces(vstate, operator, kwargs)


@_expect_and_forces.dispatch
def _expect_and_forces_discrete(
    vstate: Any, operator: DiscreteOperator, kwargs: dict[str, Any]
):
    if not getattr(operator, "is_hermitian", False):
        raise NeuralqxValueError("Forces are only defined for Hermitian operators.")
    terms = discrete_linear_terms(operator)
    if terms is not None and len(terms) > 1:
        return _expect_and_forces_sequence(vstate, (operator,), kwargs)
    samples = kwargs.pop("samples", None)
    if samples is None:
        samples = vstate.samples
    operator_streaming_chunk_size = kwargs.pop("operator_streaming_chunk_size", None)
    operator_chunk_size = kwargs.pop("operator_chunk_size", None)
    options = LocalEstimatorOptions.resolve(
        vstate,
        options=kwargs.pop("options", None),
        chunk_size=kwargs.pop("chunk_size", None),
        operator_sharding=kwargs.pop("operator_sharding", None),
        operator_streaming=kwargs.pop("operator_streaming", None),
        operator_streaming_chunk_size=operator_streaming_chunk_size,
        operator_chunk_size=operator_chunk_size,
        connection_deduplication=kwargs.pop("connection_deduplication", None),
    )
    if kwargs:
        unknown = ", ".join(sorted(kwargs))
        raise NeuralqxTypeError(
            f"Unexpected expect_and_forces keyword argument(s): {unknown}."
        )
    # Local estimator dispatch owns Hilbert space validation and registered
    # operator overrides. Only fuse the standard summary and its pullback.
    estimators = local_estimators(vstate, operator, samples=samples, options=options)
    layout = chunked_model_layout(
        samples, (vstate.parameters, vstate.model_state), options.chunk_size
    )
    if type(estimators) is LocalEstimators:
        return _statistics_and_forces(
            vstate.apply_variables_kernel,
            vstate.merge_variables_kernel,
            vstate.parameters,
            vstate.model_state,
            jnp.asarray(samples),
            jnp.asarray(estimators.data),
            options.chunk_size,
            layout=layout,
        )
    flat_samples, _sample_shape = flatten_samples(samples, operator.hilbert.size)
    stats = estimators.to_stats()
    forces = _forces_from_local_values_kernel(
        vstate.apply_variables_kernel,
        vstate.merge_variables_kernel,
        vstate.parameters,
        vstate.model_state,
        flat_samples,
        estimators.data.reshape((-1,)),
        stats.mean,
        options.chunk_size,
        layout=layout,
    )
    return stats, forces


@instrument(
    "gradient.statistics_and_forces", detail="detailed", category="neuralqx.gradient"
)
@partial(
    jax.jit,
    static_argnames=("apply_variables", "merge_variables", "chunk_size", "layout"),
)
def _statistics_and_forces(
    apply_variables,
    merge_variables,
    parameters,
    model_state,
    samples,
    values,
    chunk_size,
    *,
    layout=None,
):
    # Only the model consumes flattened configurations. Preserve chain
    # boundaries for diagnostics and use their same global mean in the VJP.
    stats = statistics(values)
    flat = samples.reshape((-1, samples.shape[-1]))
    forces = _forces_from_local_values_kernel(
        apply_variables,
        merge_variables,
        parameters,
        model_state,
        flat,
        values.reshape((-1,)),
        stats.mean,
        chunk_size,
        layout=layout,
    )
    return stats, forces


@dispatch
def _expect_and_forces(vstate: Any, operator: Any, kwargs: dict[str, Any]):
    if isinstance(operator, Squared):
        raise NeuralqxValueError(
            "Covariance forces are not valid for Squared operators because "
            "their positive local estimator depends on the variational "
            "parameters. Use expect_and_grad instead."
        )
    if not getattr(operator, "is_hermitian", False):
        raise NeuralqxValueError("Forces are only defined for Hermitian operators.")
    samples = kwargs.pop("samples", None)
    if samples is None:
        samples = vstate.samples
    options = LocalEstimatorOptions.resolve(vstate, **kwargs)
    estimators = local_estimators(vstate, operator, samples=samples, options=options)
    stats = estimators.to_stats()
    forces = forces_from_local_values(
        vstate, samples, estimators.data, stats=stats, chunk_size=options.chunk_size
    )
    return stats, forces


@partial(
    jax.jit,
    static_argnames=(
        "apply_variables",
        "merge_variables",
        "sample_shape",
        "chunk_size",
    ),
)
def _expect_and_forces_from_connections_kernel(
    apply_variables: Any,
    merge_variables: Any,
    variables: Any,
    parameters: Any,
    model_state: Any,
    flat_samples: jax.Array,
    x_primes: jax.Array,
    mels: jax.Array,
    sample_shape: tuple[int, ...],
    chunk_size: int | None,
) -> tuple[Stats, Any]:
    flat_values = local_values_from_connections(
        apply_variables,
        variables,
        flat_samples,
        x_primes,
        mels,
        chunk_size=chunk_size,
    )
    return _statistics_and_forces(
        apply_variables,
        merge_variables,
        parameters,
        model_state,
        flat_samples,
        flat_values.reshape(sample_shape),
        chunk_size,
    )


@instrument(
    "gradient.centered_pullback", detail="detailed", category="neuralqx.gradient"
)
def forces_from_local_values(
    vstate: Any,
    samples: Any,
    local_values: Any,
    *,
    stats: Stats | None = None,
    chunk_size: int | None = None,
) -> Any:
    """Compute covariance forces using one VJP through ``logpsi``."""
    flat_samples, _sample_shape = flatten_samples(samples, vstate.hilbert.size)
    flat_values = jnp.asarray(local_values).reshape((-1,))
    if stats is None:
        stats = statistics(local_values)
    flat_samples = place_sample_batch(flat_samples)
    flat_values = place_sample_batch(flat_values)
    chunk_size = vstate.chunk_size if chunk_size is None else chunk_size
    return _forces_from_local_values_kernel(
        vstate.apply_variables_kernel,
        vstate.merge_variables_kernel,
        vstate.parameters,
        vstate.model_state,
        flat_samples,
        flat_values,
        stats.mean,
        chunk_size,
        layout=chunked_model_layout(
            flat_samples, (vstate.parameters, vstate.model_state), chunk_size
        ),
    )


@instrument("gradient.pullback", detail="detailed", category="neuralqx.gradient")
def forces_from_cotangent(
    vstate: Any,
    samples: Any,
    cotangent: Any,
) -> Any:
    """Pull back a precomputed log-amplitude cotangent over ``samples``."""
    flat_samples, _sample_shape = flatten_samples(samples, vstate.hilbert.size)
    flat_cotangent = jnp.asarray(cotangent).reshape((-1,))
    flat_samples = place_sample_batch(flat_samples)
    flat_cotangent = place_sample_batch(flat_cotangent)
    return _forces_from_cotangent_kernel(
        vstate.apply_variables_kernel,
        vstate.merge_variables_kernel,
        vstate.parameters,
        vstate.model_state,
        flat_samples,
        flat_cotangent,
        vstate.chunk_size,
        layout=chunked_model_layout(
            flat_samples, (vstate.parameters, vstate.model_state), vstate.chunk_size
        ),
    )


@partial(
    jax.jit,
    static_argnames=("apply_variables", "merge_variables", "chunk_size", "layout"),
)
def _forces_from_local_values_kernel(
    apply_variables: Any,
    merge_variables: Any,
    parameters: Any,
    model_state: Any,
    flat_samples: jax.Array,
    flat_values: jax.Array,
    mean: Any,
    chunk_size: int | None,
    *,
    layout=None,
) -> Any:
    with jax.named_scope("gradient.center_cotangent"):
        centered = flat_values - mean
        n_samples = jnp.asarray(flat_values.shape[0], dtype=jnp.result_type(centered))
        cotangent = jnp.conjugate(centered) / n_samples
        return _forces_from_cotangent_kernel(
            apply_variables,
            merge_variables,
            parameters,
            model_state,
            flat_samples,
            cotangent,
            chunk_size,
            layout=layout,
        )


@partial(
    jax.jit,
    static_argnames=("apply_variables", "merge_variables", "chunk_size", "layout"),
)
def _forces_from_cotangent_kernel(
    apply_variables: Any,
    merge_variables: Any,
    parameters: Any,
    model_state: Any,
    flat_samples: jax.Array,
    cotangent: jax.Array,
    chunk_size: int | None,
    *,
    layout=None,
) -> Any:

    def logpsi_params(params):
        variables = merge_variables(params, model_state)
        logs = apply_batched(
            apply_variables,
            variables,
            flat_samples,
            chunk_size=chunk_size,
            layout=layout,
        )
        # A real wavefunction can have complex local energies. Embed its logs
        # in the complex output space before taking the pullback. This keeps
        # the two real parameter coordinates independent on complex leaves.
        if jnp.iscomplexobj(cotangent) and not jnp.iscomplexobj(logs):
            return logs.astype(jnp.result_type(logs, cotangent))
        return logs

    with jax.named_scope("gradient.forward_linearize"):
        logpsi, pullback = neuralqx_vjp(logpsi_params, parameters, conjugate=True)
    with jax.named_scope("gradient.backward_pullback"):
        force = pullback(cotangent)[0]
        kinds = {jnp.iscomplexobj(p) for p in jax.tree.leaves(parameters)}
        if jnp.iscomplexobj(logpsi) and kinds == {False, True}:
            # JAX projects cotangents of real inputs onto the real axis. On a
            # mixed tree the complex leaves already have both coordinates.
            # Recover Im(conj(c J)) on each real leaf from Re(i c J).
            quadrature = pullback(1j * cotangent)[0]

            def complete_leaf(param, projected, imaginary):
                if jnp.issubdtype(jnp.asarray(param).dtype, jnp.floating):
                    return projected + 1j * imaginary
                return projected

            force = jax.tree.map(complete_leaf, parameters, force, quadrature)
        return force


@jax.jit
def force_to_grad(forces: Any, parameters: Any, *, machine_pow: Any = 2.0) -> Any:
    """Convert valid covariance forces to optimizer-compatible gradients.

    Scaling by ``machine_pow`` is sufficient for a parameter-independent
    diagonal estimator. For off-diagonal Hermitian operators this formula
    requires Born sampling, with ``machine_pow=2``. Use ``expect_and_grad``
    to select the full derivative when those conditions do not hold.
    """

    with jax.named_scope("gradient.convert_parameters"):

        def convert(force_leaf: Any, param_leaf: Any) -> Any:
            force_arr = jnp.asarray(force_leaf)
            param_arr = jnp.asarray(param_leaf)
            scale = jnp.asarray(machine_pow, dtype=force_arr.dtype)
            if jnp.iscomplexobj(param_arr):
                return (scale * force_arr).astype(param_arr.dtype)
            return jnp.real(scale * force_arr).astype(param_arr.dtype)

        return jax.tree_util.tree_map(convert, forces, parameters)


def _dispatch_power(vstate):
    # Other implementations of the variational state protocol need only
    # expose machine_pow, and may supply it as a Python scalar already.
    return getattr(vstate, "_dispatch_machine_pow", vstate.machine_pow)


def can_use_covariance(operator: Any, *, machine_pow: Any = 2.0) -> bool:
    """Check Hermiticity, estimator semantics, and the sampling distribution."""
    if contains_residual(operator):
        return False
    if is_operator_sequence(operator):
        return all(
            can_use_covariance(item, machine_pow=machine_pow) for item in operator
        )
    if isinstance(operator, Squared):
        return False
    if isinstance(operator, PenaltyCost):
        return bool(
            operator.is_hermitian
            and can_use_covariance(operator.cost_operator, machine_pow=machine_pow)
        )
    return bool(getattr(operator, "is_hermitian", False)) and (
        machine_pow_is_two(machine_pow) or bool(getattr(operator, "is_diagonal", False))
    )


def machine_pow_is_two(machine_pow: Any) -> bool:
    """Require exactly Born sampling before using a Born-only identity."""
    try:
        return bool(machine_pow == 2.0)
    except (TypeError, ValueError):
        return False


__all__ = [
    "can_use_covariance",
    "expect_and_forces",
    "force_to_grad",
    "forces_from_cotangent",
    "forces_from_local_values",
]
