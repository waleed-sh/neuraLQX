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
from neuralqx.operator import ComputationalOperator
from neuralqx.operator import DiscreteOperator
from neuralqx.operator import Squared
from neuralqx.operator import SumOfSquares
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError

from .importance import _amplitude_reference
from .importance import _scaled_action
from .kernels import prepare_discrete_connections
from .sharded import model_work_layout


class _RowAdapter(ComputationalOperator):
    """Allow a public-only DiscreteOperator to participate in matrix products."""

    rows: DiscreteOperator

    @property
    def dtype(self):
        return self.rows.dtype

    @property
    def max_conn_size(self):
        return self.rows.max_conn_size

    @property
    def is_hermitian(self):
        return self.rows.is_hermitian

    @property
    def is_diagonal(self):
        return self.rows.is_diagonal

    @property
    def adjoint(self):
        return _linear(self.rows.adjoint)

    def _get_conn_padded_kernel(self, state):
        x, m = self.rows.get_conn_padded(state[None, :])
        return x[0], m[0]

    def _get_conn_padded_batch_kernel(self, states):
        return self.rows.get_conn_padded(states)


def _linear(op):
    if isinstance(op, ComputationalOperator):
        return op
    if isinstance(op, DiscreteOperator):
        return _RowAdapter(op.hilbert, op)
    if isinstance(op, Squared):
        a = _linear(op.operator)
        return (a if a.is_hermitian else a.adjoint) @ a
    if isinstance(op, SumOfSquares):
        return sum(_linear(term) for term in op)
    raise NeuralqxTypeError("A connected moment needs a discrete linear action.")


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


@dataclass(frozen=True)
class FluctuationPlan:
    """Fixed connectivity, independent of parameters and of the sampling law."""

    moment: _Moment
    connections: tuple
    layout: object

    def evaluate(self, apply, variables, samples, *, chunk_size, log_density=None):
        return _evaluate(
            apply,
            variables,
            samples,
            self.connections,
            log_density,
            moment=self.moment,
            chunk_size=chunk_size,
            layout=self.layout,
        )


def prepare_fluctuation(vstate, operator, flat, options, *, with_score=False):
    """Build only the rows needed for the chosen ordering and support."""
    from neuralqx.vqs.expectation.forces import _dispatch_power
    from neuralqx.vqs.expectation.forces import machine_pow_is_two

    if not getattr(vstate, "importance_sampling_enabled", False) and not machine_pow_is_two(
        _dispatch_power(vstate)
    ):
        raise NeuralqxValueError(
            "Quantum fluctuations require Born sampling or explicit importance weights."
        )
    single = operator.other is None
    same = single or operator.operator is operator.other
    a = _linear(operator.operator)
    b = a if same else _linear(operator.other)
    diagonal = a.is_diagonal and b.is_diagonal
    factorized = operator.assume_full_support and not diagonal
    if factorized and getattr(getattr(vstate, "framework", None), "has_projector", False):
        raise NeuralqxValueError(
            "Projected states require the default support-safe fluctuation estimator."
        )
    actions = [a] if same else [a, b]
    if not (diagonal or factorized):
        if single:
            actions.append((a if a.is_hermitian else a.adjoint) @ a)
        else:
            actions.append(a @ b)
            # For Hermitian parents <BA> = conj(<AB>), even at a node.
            if operator.symmetrized and not (same or operator.is_hermitian):
                actions.append(b @ a)
    moment = _Moment(
        single,
        a.is_hermitian,
        b.is_hermitian,
        operator.is_hermitian,
        diagonal,
        factorized,
        same,
        with_score,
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
    return FluctuationPlan(moment, connections, model_work_layout(flat, vstate.variables))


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


def _influence(moment, amplitude, actions, weighted):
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

    if moment.with_score:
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
    return (numerator.real if moment.real_result else numerator), d if weighted else None


@partial(jax.jit, static_argnames=("apply", "moment", "chunk_size", "layout"))
def _evaluate(apply, variables, samples, connections, density, *, moment, chunk_size, layout):
    if layout is None:
        amplitude, actions = _actions(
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
        amplitude, actions = mapped(variables, samples, connections, density)
    if moment.with_score:
        log_pdf = amplitude
        rows, _ = _influence(moment, jnp.ones_like(log_pdf), actions, False)
        return rows, log_pdf
    return _influence(moment, amplitude, actions, density is not None)
