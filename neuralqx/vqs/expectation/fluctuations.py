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


"""Fused pullback of a real variance or complex connected moment."""

from dataclasses import replace
from functools import partial

import jax.numpy as jnp

import jax
from neuralqx.jax.differentiation import vjp
from neuralqx.jax.differentiation.real import split_tree_to_real
from neuralqx.sampler.importance import WeightedLocalEstimators
from neuralqx.vqs.estimators.fluctuations import FluctuationPlan
from neuralqx.vqs.estimators.fluctuations import prepare_fluctuation
from neuralqx.vqs.estimators.options import LocalEstimatorOptions
from neuralqx.vqs.estimators.statistics import statistics
from neuralqx.vqs.estimators.utils import estimator_samples
from neuralqx.vqs.estimators.utils import flatten_samples
from neuralqx.vqs.estimators.utils import validate_operator_hilbert


def fluctuation_gradient(vstate, operator, kwargs):
    """Prepare connectivity before AD and keep adaptive proposal updates in one place."""
    if getattr(vstate, "importance_sampling_enabled", False) and getattr(
        getattr(vstate.sampler, "importance_sampling", None), "adaptive", False
    ):
        from .importance import importance_expect_and_grad

        return importance_expect_and_grad(vstate, operator, kwargs)

    kwargs = dict(kwargs)
    samples = estimator_samples(vstate, kwargs.pop("samples", None))
    options = LocalEstimatorOptions.resolve(vstate, **kwargs)
    validate_operator_hilbert(vstate, operator)
    flat, shape = flatten_samples(samples, vstate.hilbert.size)
    measure = (
        vstate.sampling_measure_for(samples)
        if getattr(vstate, "importance_sampling_enabled", False)
        else None
    )
    plan = prepare_fluctuation(vstate, operator, flat, options, with_score=measure is None)
    stats, gradient, weights = _pullback(
        vstate.apply_variables_kernel,
        vstate.merge_variables_kernel,
        vstate.parameters,
        vstate.model_state,
        flat,
        plan.connections,
        None if measure is None else measure.log_density.reshape(-1),
        variance_weight=plan.variance_weight,
        moment=plan.moment,
        layout=plan.layout,
        sample_shape=shape,
        chunk_size=options.chunk_size,
    )
    if weights is not None:
        vstate._cache_importance_weights(samples, weights)
    return stats, gradient


@partial(
    jax.jit, static_argnames=("apply", "merge", "moment", "layout", "sample_shape", "chunk_size")
)
def _pullback(
    apply,
    merge,
    parameters,
    model_state,
    samples,
    connections,
    density,
    *,
    moment,
    layout,
    sample_shape,
    chunk_size,
    variance_weight=None,
):
    # This pullback only differentiates the global ratio. For adaptive
    # sampling the per-row JVP must still differentiate the centring means.
    plan = FluctuationPlan(
        replace(moment, detach_centers=True), connections, layout, variance_weight
    )
    coordinates, reassemble = split_tree_to_real(parameters)

    def loss(params):
        variables = merge(reassemble(params), model_state)
        values, aux = plan.evaluate(
            apply, variables, samples, chunk_size=chunk_size, log_density=density
        )
        if density is None:
            # At the current parameters the score term vanishes in value.
            # Its derivative accounts for the change in the sampling law.
            centered = jax.lax.stop_gradient(values - values.mean())
            score = aux - jax.lax.stop_gradient(aux)
            return jnp.mean(values + centered * score), (values, None)
        mean = values.sum() / aux.sum()
        if variance_weight is not None and moment.real_a:
            mean = mean.real
        return mean, (values, aux)

    value, pullback, (rows, norm) = vjp(loss, coordinates, has_aux=True)
    gradient = reassemble(pullback(jnp.ones_like(value))[0])
    if norm is None:
        return statistics(rows.reshape(sample_shape)), gradient, None
    estimates = WeightedLocalEstimators(rows.reshape(sample_shape), norm.reshape(sample_shape))
    return estimates.to_stats(), gradient, estimates.weights
