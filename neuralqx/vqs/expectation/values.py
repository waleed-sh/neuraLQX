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


"""Expectation-value dispatch."""

from __future__ import annotations

from typing import Any

from plum import dispatch

from neuralqx.operator.wrappers import PenaltyCost
from neuralqx.operator.wrappers import QuantumFluctuation
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.vqs.estimators import Stats
from neuralqx.vqs.estimators import local_estimators

from .penalties import penalty_expect


def expect(vstate: Any, operator: Any, **kwargs: Any) -> Stats:
    """Estimate ``<operator>`` from local estimators."""
    return _expect(vstate, operator, kwargs)


@dispatch
def _expect(vstate: Any, operator: object, kwargs: dict[str, Any]) -> Stats:
    return local_estimators(vstate, operator, **kwargs).to_stats()


@_expect.dispatch
def _expect_fluctuation(vstate: Any, operator: QuantumFluctuation, kwargs: dict[str, Any]) -> Stats:
    from neuralqx.vqs.estimators.fluctuations import prepare_fluctuation
    from neuralqx.vqs.estimators.options import LocalEstimatorOptions
    from neuralqx.vqs.estimators.utils import estimator_samples
    from neuralqx.vqs.estimators.utils import flatten_samples
    from neuralqx.vqs.estimators.utils import validate_operator_hilbert

    jackknife = kwargs.pop("jackknife", False)
    if type(jackknife) is not bool:
        raise NeuralqxTypeError("jackknife must be a static boolean.")
    if not jackknife:
        return local_estimators(vstate, operator, **kwargs).to_stats()
    validate_operator_hilbert(vstate, operator)
    samples = estimator_samples(vstate, kwargs.pop("samples", None))
    options = LocalEstimatorOptions.resolve(vstate, **kwargs)
    flat, shape = flatten_samples(samples, vstate.hilbert.size)
    if len(shape) < 2 or shape[0] < 2 or not flat.size:
        raise NeuralqxValueError("The jackknife requires at least two independent chains.")
    plan = prepare_fluctuation(vstate, operator, flat, options, jackknife_shape=shape)
    measure = (
        vstate.sampling_measure_for(samples)
        if getattr(vstate, "importance_sampling_enabled", False)
        else None
    )
    stats, weights = plan.evaluate(
        vstate.apply_variables_kernel,
        vstate.variables,
        flat,
        chunk_size=options.chunk_size,
        log_density=None if measure is None else measure.log_density.reshape(-1),
    )
    if weights is not None:
        vstate._cache_importance_weights(samples, weights)
    return stats


@_expect.dispatch
def _expect_penalty(vstate: Any, operator: PenaltyCost, kwargs: dict[str, Any]) -> Stats:
    return penalty_expect(vstate, operator, kwargs)


__all__ = ["expect"]
