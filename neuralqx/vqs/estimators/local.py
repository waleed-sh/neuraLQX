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


"""Plum-dispatched local estimator entry points."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from plum import dispatch

from neuralqx.config import config
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import QuantumFluctuation
from neuralqx.operator import Squared
from neuralqx.operator.embedding import contains_residual
from neuralqx.operator.wrappers import PenaltyCost
from neuralqx.operator.wrappers import penalty_local_value_coefficients
from neuralqx.profile._instrumentation import instrument
from neuralqx.profile._instrumentation import operator_region
from neuralqx.sampler.importance.measure import WeightedLocalEstimators
from neuralqx.utils.errors import NeuralqxNotImplementedError
from neuralqx.utils.typing import EstimatorRule

from .connectivity import prepare_estimator
from .kernels import discrete_operator_local_values
from .kernels import discrete_operator_terms_local_values
from .kernels import squared_operator_local_values
from .operators import discrete_linear_terms
from .operators import is_operator_sequence
from .operators import mean_variance_loss
from .operators import needs_nodal_residual
from .options import LocalEstimatorOptions
from .statistics import LocalEstimators
from .utils import estimator_samples
from .utils import validate_operator_hilbert


@instrument("estimator.local_values", detail="detailed", category="neuralqx.estimator")
def local_estimators(
    vstate: Any,
    operator: Any,
    *,
    samples: Any | None = None,
    options: LocalEstimatorOptions | None = None,
    chunk_size: int | None = None,
    operator_sharding: bool | None = None,
    operator_streaming: bool | None = None,
    operator_streaming_chunk_size: int | None = None,
    operator_chunk_size: int | None = None,
    connection_deduplication: bool | None = None,
) -> LocalEstimators | WeightedLocalEstimators:
    """Compute per-sample local estimators for ``operator`` on ``vstate``."""
    samples = estimator_samples(vstate, samples)
    options = LocalEstimatorOptions.resolve(
        vstate,
        options=options,
        chunk_size=chunk_size,
        operator_sharding=operator_sharding,
        operator_streaming=operator_streaming,
        operator_streaming_chunk_size=operator_streaming_chunk_size,
        operator_chunk_size=operator_chunk_size,
        connection_deduplication=connection_deduplication,
    )
    validate_operator_hilbert(vstate, operator)
    if (
        getattr(vstate, "importance_sampling_enabled", False)
        or contains_residual(operator)
        or needs_nodal_residual(vstate, operator)
    ) and not isinstance(operator, PenaltyCost):
        from .importance import importance_local_estimators

        return importance_local_estimators(vstate, operator, samples, options)
    if mean_variance_loss(operator) is not None:
        return _fluctuation_rows(vstate, operator, samples, options)
    if options.operator_sharding is True or (
        options.operator_sharding is None and config.get("operator_sharding_enabled")
    ):
        from neuralqx.jax.sharding.operators.squared import sharded_squared_values
        from neuralqx.jax.sharding.operators.squared import squared_term_plan

        from .operators import squared_operator_parents

        parents = squared_operator_parents(operator)
        if parents is not None:
            flat = jnp.asarray(samples).reshape((-1, vstate.hilbert.size))
            plan = squared_term_plan(
                parents, len(flat), enabled=options.operator_sharding
            )
            if plan is not None:
                values = sharded_squared_values(
                    vstate.apply_variables_kernel,
                    vstate.variables,
                    flat,
                    parents,
                    plan,
                    chunk_size=options.chunk_size,
                    operator_streaming=options.operator_streaming,
                    operator_streaming_chunk_size=options.operator_streaming_chunk_size,
                )
                return LocalEstimators(values.reshape(jnp.shape(samples)[:-1]))
    terms = discrete_linear_terms(operator)
    if is_operator_sequence(operator) or (terms is not None and len(terms) > 1):
        prepared = _prepared_local_values(vstate, operator, samples, options)
        if prepared is not None:
            return prepared
    if terms is not None and (is_operator_sequence(operator) or len(terms) > 1):
        values = discrete_operator_terms_local_values(
            vstate.apply_variables_kernel,
            vstate.variables,
            samples,
            terms,
            chunk_size=options.chunk_size,
            operator_sharding=options.operator_sharding,
            operator_streaming=options.operator_streaming,
            operator_streaming_chunk_size=options.operator_streaming_chunk_size,
        )
        return LocalEstimators(values)
    if is_operator_sequence(operator):
        total = None
        for index, item in enumerate(operator):
            with operator_region(item, index, operation="local_values"):
                values = local_estimators(
                    vstate, item, samples=samples, options=options
                ).data
            total = values if total is None else total + values
        assert total is not None
        return LocalEstimators(total)
    return local_estimator_kernel(
        vstate,
        operator,
        samples,
        options,
    )


@dispatch
def local_estimator_kernel(
    vstate: Any,
    operator: DiscreteOperator,
    samples: Any,
    options: LocalEstimatorOptions,
) -> LocalEstimators:
    prepared = _prepared_local_values(vstate, operator, samples, options)
    if prepared is not None:
        return prepared
    values = discrete_operator_local_values(
        vstate.apply_variables_kernel,
        vstate.variables,
        samples,
        operator,
        chunk_size=options.chunk_size,
        operator_streaming=options.operator_streaming,
        operator_streaming_chunk_size=options.operator_streaming_chunk_size,
    )
    return LocalEstimators(values)


@local_estimator_kernel.dispatch
def _fluctuation_local_estimator_kernel(
    vstate: Any,
    operator: QuantumFluctuation,
    samples: Any,
    options: LocalEstimatorOptions,
) -> LocalEstimators:
    return _fluctuation_rows(vstate, operator, samples, options)


def _fluctuation_rows(vstate, operator, samples, options):
    from .fluctuations import prepare_fluctuation

    flat = jnp.asarray(samples).reshape((-1, vstate.hilbert.size))
    plan = prepare_fluctuation(vstate, operator, flat, options)
    values, _ = plan.evaluate(
        vstate.apply_variables_kernel, vstate.variables, flat, chunk_size=options.chunk_size
    )
    return LocalEstimators(values.reshape(jnp.shape(samples)[:-1]))


@local_estimator_kernel.dispatch
def _squared_local_estimator_kernel(
    vstate: Any,
    operator: Squared,
    samples: Any,
    options: LocalEstimatorOptions,
) -> LocalEstimators:
    prepared = _prepared_local_values(vstate, operator, samples, options)
    if prepared is not None:
        return prepared
    values = squared_operator_local_values(
        vstate.apply_variables_kernel,
        vstate.variables,
        samples,
        operator,
        chunk_size=options.chunk_size,
        operator_streaming=options.operator_streaming,
        operator_streaming_chunk_size=options.operator_streaming_chunk_size,
    )
    return LocalEstimators(values)


@instrument(
    "estimator.prepare_shared", detail="developer", category="neuralqx.estimator"
)
def _prepared_local_values(vstate, operator, samples, options):
    plan = prepare_estimator(
        operator,
        samples,
        operator_sharding=options.operator_sharding,
        operator_streaming=options.operator_streaming,
        operator_streaming_chunk_size=options.operator_streaming_chunk_size,
        enabled=options.connection_deduplication,
    )
    if plan is None:
        return None
    flat = jnp.asarray(samples).reshape((-1, vstate.hilbert.size))
    values = plan.evaluate(
        vstate.apply_variables_kernel,
        vstate.variables,
        flat,
        chunk_size=options.chunk_size,
    )
    return LocalEstimators(values.reshape(jnp.shape(samples)[:-1]))


@local_estimator_kernel.dispatch
def _penalty_local_estimator_kernel(
    vstate: Any,
    penalty: PenaltyCost,
    samples: Any,
    options: LocalEstimatorOptions,
) -> LocalEstimators | WeightedLocalEstimators:
    parent = local_estimators(
        vstate,
        penalty.cost_operator,
        samples=samples,
        options=options,
    )
    parent_stats = parent.to_stats()
    scale, shift = penalty_local_value_coefficients(penalty, parent_stats.mean)
    if isinstance(parent, WeightedLocalEstimators):
        return WeightedLocalEstimators(
            jnp.asarray(scale) * parent.numerator
            + jnp.asarray(shift) * parent.denominator,
            parent.denominator,
        )
    values = jnp.asarray(scale) * parent.data + jnp.asarray(shift)
    return LocalEstimators(values)


# Plum compares specificity before precedence. With beartype 0.23.1, Any
# can also compare as a subtype of a concrete operator. Use object as the base.
@local_estimator_kernel.dispatch(precedence=-100)
def local_estimator_kernel_fallback(
    vstate: Any,
    operator: object,
    samples: Any,
    options: LocalEstimatorOptions,
) -> LocalEstimators:
    del vstate, samples, options
    raise NeuralqxNotImplementedError(
        f"local_estimators is not implemented for operator type {type(operator).__name__}."
    )


def register_local_estimator(
    fn: EstimatorRule | None = None,
    *,
    precedence: int = 0,
):
    """Register a custom local-estimator kernel.

    Custom kernels should have signature
    ``(vstate, operator, samples, options) -> LocalEstimators`` and type-annotate
    the operator argument. The returned values must preserve ``samples.shape[:-1]``.
    """
    decorator = local_estimator_kernel.dispatch(precedence=precedence)
    if fn is None:
        return decorator
    return decorator(fn)


__all__ = [
    "EstimatorRule",
    "LocalEstimatorOptions",
    "LocalEstimators",
    "local_estimator_kernel",
    "local_estimators",
    "register_local_estimator",
]
