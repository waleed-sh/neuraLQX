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


"""Joint connected moments with the same sample ownership as the state."""

from dataclasses import dataclass
from functools import partial

import jax.numpy as jnp

import jax
from jax.sharding import PartitionSpec as P
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.shard_map import varying_over
from neuralqx.jax.streaming import apply_batched
from neuralqx.sampler.importance import WeightedLocalEstimators
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.stats import statistics

from .importance import _amplitude_reference
from .importance import _scaled_action
from .kernels import prepare_discrete_connections
from .operators import mean_variance_loss
from .sharded import model_work_layout


@dataclass(frozen=True)
class _Moment:
    single: bool
    real_a: bool
    real_b: bool
    real_result: bool
    diagonal: bool
    factorized: bool
    same_action: bool
    with_score: bool
    jackknife_shape: tuple | None
    detach_centers: bool = False


@dataclass(frozen=True)
class FluctuationPlan:
    """Fixed connectivity, independent of parameters and of the sampling law."""

    moment: _Moment
    connections: tuple
    layout: object
    variance_weight: object = None

    def evaluate(self, apply, variables, samples, *, chunk_size, log_density=None):
        return _evaluate(
            apply,
            variables,
            samples,
            self.connections,
            log_density,
            self.variance_weight,
            moment=self.moment,
            chunk_size=chunk_size,
            layout=self.layout,
        )


def prepare_fluctuation(vstate, operator, flat, options, *, with_score=False, jackknife_shape=None):
    """Build only the rows needed for the chosen ordering and support."""
    from neuralqx.vqs.expectation.forces import _dispatch_power
    from neuralqx.vqs.expectation.forces import machine_pow_is_two

    if not getattr(vstate, "importance_sampling_enabled", False) and not machine_pow_is_two(
        _dispatch_power(vstate)
    ):
        raise NeuralqxValueError(
            "Quantum fluctuations require Born sampling or explicit importance weights."
        )
    variance_weight = None
    combined = mean_variance_loss(operator)
    if combined is not None:
        from neuralqx.jax.sharding.placement import replicas_for
        from neuralqx.jax.sharding.placement import shared_operand

        operator, variance_weight = combined
        replicas = replicas_for(flat)
        if replicas is not None:
            variance_weight = shared_operand(variance_weight, replicas)
    actions = operator._moment_actions
    single = operator.other is None
    same = single or operator.operator is operator.other
    a = actions[0]
    b = a if same else actions[1]
    diagonal = a.is_diagonal and b.is_diagonal
    factorized = operator.assume_full_support and not diagonal
    if factorized and getattr(getattr(vstate, "framework", None), "has_projector", False):
        raise NeuralqxValueError(
            "Projected states require the default support-safe fluctuation estimator."
        )
    moment = _Moment(
        single,
        a.is_hermitian,
        b.is_hermitian,
        operator.is_hermitian,
        diagonal,
        factorized,
        same,
        with_score,
        jackknife_shape,
    )
    connections = tuple(
        prepare_discrete_connections(
            action,
            flat,
            operator_streaming=options.operator_streaming,
            operator_streaming_chunk_size=options.operator_streaming_chunk_size,
        )
        for action in actions
    )
    return FluctuationPlan(
        moment, connections, model_work_layout(flat, vstate.variables), variance_weight
    )


def _actions(apply, variables, samples, connections, density, moment, chunk_size, axes):
    # A single common source evaluation and scale keep numerator and norm
    # consistent, including when a sampled source has zero Born weight.
    if density is not None:
        amplitude, reference = _amplitude_reference(
            apply, variables, samples, density, chunk_size=chunk_size, axis_name=axes
        )
    elif moment.diagonal and not moment.with_score:
        amplitude = jnp.ones(len(samples), dtype=jnp.result_type(float))
    else:
        reference = apply_batched(apply, variables, samples, chunk_size=chunk_size)
        amplitude = jnp.ones_like(reference.real)

    def action(connection):
        if moment.diagonal:
            _, mels, owners = connection
            if owners is None:
                return mels.sum(axis=-1)
            return jnp.zeros(len(samples), mels.dtype).at[owners].add(mels)
        return _scaled_action(
            apply, variables, samples, connection, reference, chunk_size=chunk_size
        )

    source = 2 * reference.real if moment.with_score else amplitude
    return source, tuple(action(c) for c in connections)


def _influence(moment, amplitude, actions, weighted, variance_weight):
    """Return the connected estimate plus its centred first-order influence.

    For x = <A>, y = <B>, each row contributes n_AB - y n_A - x n_B
    + xy d. Its global ratio is <AB> - xy. Fluctuations of all three
    moments and their common denominator therefore enter the same error bar.
    """
    d = abs(amplitude) ** 2 if weighted else amplitude
    a, *rest = actions
    b = a if moment.same_action else rest.pop(0)
    multiplier = d if moment.diagonal else jnp.conj(amplitude)
    na = multiplier * a
    nb = multiplier * b
    if moment.real_a:
        na = na.real
    if moment.real_b:
        nb = nb.real
    # Pack the small global sums together. No configurations or row vectors
    # have to move between sample workers.
    components = [na] if moment.same_action else [na, nb]
    if weighted:
        components.append(d)
    sums = jnp.sum(jnp.stack(components, axis=-1), axis=0)
    norm = sums[-1].real if weighted else d.size
    x = sums[0] / norm
    y = x if moment.same_action else sums[1] / norm
    if moment.real_a:
        x = x.real
    if moment.real_b:
        y = y.real

    if moment.with_score or moment.detach_centers:
        # In a global mean the derivatives of both centring constants
        # cancel exactly. Avoid reducing their zero cotangents over workers.
        x, y = jax.lax.stop_gradient((x, y))
    if moment.diagonal:
        centered = a - x
        numerator = d * (abs(centered) ** 2 if moment.single else centered * (b - y))
    elif moment.factorized and moment.single:
        numerator = abs(a - x * amplitude) ** 2
    elif moment.single:
        joint = (multiplier * rest[0]).real
        numerator = joint - 2 * (jnp.conj(x) * na).real + abs(x) ** 2 * d
    else:
        if moment.factorized:
            joint = jnp.conj(a) * b
        else:
            product = rest[0] if len(rest) == 1 else (rest[0] + rest[1]) / 2
            joint = multiplier * product
        numerator = joint - y * na - x * nb + (x * y) * d
    if moment.real_result:
        numerator = numerator.real
    if variance_weight is not None:
        # Keep the original complex energy rows for joint chain statistics.
        numerator = multiplier * a + variance_weight * numerator
    if moment.jackknife_shape is not None:
        return _jackknife(moment, numerator, d, na - x * d, nb - y * d, weighted)
    return numerator, d if weighted else None


def _jackknife(moment, numerator, d, da, db, weighted):
    """Delete whole independent chains using sufficient statistics only.

    For any subset S, averaging the full-batch influence rows over S
    misses exactly the product of the shifts of its two means. Subtract
    that term to recover each refit without evaluating a model again.
    """
    shape = moment.jackknife_shape
    chains = shape[0]
    if weighted:
        estimates = WeightedLocalEstimators(numerator.reshape(shape), d.reshape(shape))
        stats, weights = estimates.to_stats(), estimates.weights
    else:
        stats, weights = statistics(numerator.reshape(shape)), None
    # Compute shifts from the omitted chain directly. Subtracting two nearly
    # equal full means loses precision when there are many chains.
    residuals = jnp.stack((numerator - stats.mean * d, da, db, d), axis=-1)
    totals = residuals.reshape(chains, -1, 4).sum(axis=1)
    mass = totals[:, 3].real
    norm = mass.sum() - mass
    # Deleting the only chain with positive weight makes the ratio undefined.
    norm = jnp.where(norm > 0, norm, jnp.nan)
    delta_a = totals[:, 1] / norm
    correction = abs(delta_a) ** 2 if moment.single else delta_a * (totals[:, 2] / norm)
    deviations = -totals[:, 0] / norm - correction
    if moment.real_result:
        deviations = deviations.real
    bias = (chains - 1) * deviations.mean()
    error = jnp.sqrt((chains - 1) * jnp.mean(abs(deviations - deviations.mean()) ** 2))
    return stats.replace(mean=stats.mean - bias, error_of_mean=error), weights


@partial(jax.jit, static_argnames=("apply", "moment", "chunk_size", "layout"))
def _evaluate(
    apply, variables, samples, connections, density, variance_weight, *, moment, chunk_size, layout
):
    if layout is None:
        source, actions = _actions(
            apply, variables, samples, connections, density, moment, chunk_size, None
        )
    else:
        axis = layout.spec[0]
        axes = axis if isinstance(axis, tuple) else (axis,)

        def local(params, batch, rows, log_density):
            index = 0
            for name in axes:
                index = index * layout.mesh.shape[name] + jax.lax.axis_index(name)
            rows = tuple(
                (x, mel, None if owner is None else owner - index * len(batch))
                for x, mel, owner in rows
            )
            return _actions(
                apply,
                varying_over(params, axes),
                batch,
                rows,
                log_density,
                moment,
                chunk_size,
                axes,
            )

        specs = jax.tree.map(lambda _: P(axis), connections)
        mapped = shard_map(
            local,
            mesh=layout.mesh,
            in_specs=(P(), P(axis), specs, None if density is None else P(axis)),
            out_specs=(P(axis), tuple(P(axis) for _ in connections)),
        )
        source, actions = mapped(variables, samples, connections, density)
    if moment.with_score:
        log_pdf = source
        rows, _ = _influence(moment, jnp.ones_like(log_pdf), actions, False, variance_weight)
        return rows, log_pdf
    return _influence(moment, source, actions, density is not None, variance_weight)
