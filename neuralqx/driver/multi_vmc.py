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


"""Multi-state VMC driver with an orthogonality penalty."""

from __future__ import annotations

from functools import partial
from math import lcm
from math import prod
from typing import Any

import jax.numpy as jnp

import jax
from neuralqx.jax.differentiation import vjp as neuralqx_vjp
from neuralqx.jax.streaming import apply_batched
from neuralqx.profile._instrumentation import instrument
from neuralqx.profile._instrumentation import region
from neuralqx.sampler.importance import WeightedLocalEstimators
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.stats import Stats
from neuralqx.vqs.estimators.sharded import model_work_layout
from neuralqx.vqs.estimators.utils import flatten_samples
from neuralqx.vqs.estimators.utils import validate_operator_hilbert

from .base import AbstractVariationalDriver
from .optim import apply_optax_update
from .optim import cast_gradient_like_parameters
from .optim import place_optimizer_state
from .optim import resolve_preconditioner


class MultiVMCDriver(AbstractVariationalDriver):
    """Joint VMC driver for several variational states."""

    def __init__(
        self,
        hamiltonian: Any,
        optimizer: Any,
        *,
        variational_states: Any,
        preconditioner: Any | None = None,
        orthogonality_strength: float = 1.0,
        loss_name: str = "Constraint",
    ) -> None:
        states = tuple(variational_states)
        if not states:
            raise NeuralqxValueError(
                "MultiVMCDriver requires at least one variational state."
            )
        if len({id(state) for state in states}) != len(states):
            raise NeuralqxValueError(
                "MultiVMCDriver requires distinct variational state objects."
            )
        for state in states:
            validate_operator_hilbert(state, hamiltonian)
            if state.hilbert != states[0].hilbert:
                raise NeuralqxValueError(
                    "All variational states must use the same Hilbert space."
                )

        super().__init__(states, loss_name=loss_name)
        self.hamiltonian = hamiltonian

        self.optimizer = optimizer

        self.optimizer_states = [optimizer.init(state.parameters) for state in states]

        self.preconditioner = resolve_preconditioner(preconditioner)

        self.orthogonality_strength = float(orthogonality_strength)

        self._last_energies: list[Any] = []

        self._last_overlaps: dict[tuple[int, int], Any] = {}

    @property
    def optimizer_states(self):
        """Optimizer histories in variational state order."""
        return self._optimizer_states

    @optimizer_states.setter
    def optimizer_states(self, values):
        self._optimizer_states = [
            place_optimizer_state(state, value)
            for state, value in zip(self.states, values, strict=True)
        ]

    @property
    def states(self) -> tuple[Any, ...]:
        return self.state

    @property
    def energy(self) -> Any:
        return self.loss_stats

    @instrument("vmc.reset", detail="developer", category="neuralqx.driver")
    def reset_step(self) -> None:
        """Invalidate each state's samples before the next joint iteration."""
        for state in self.states:
            state.reset()

    def compute_loss_and_update(self) -> tuple[Any, Any]:
        """Differentiate each energy and pair penalty, then precondition each state."""
        energies: list[Any] = []
        gradients: list[Any] = []
        for index, state in enumerate(self.states):
            with region(f"state[{index}]", category="neuralqx.driver"):
                stats, gradient = state.expect_and_grad(self.hamiltonian)
            energies.append(stats)
            gradients.append(gradient)

        overlaps: dict[tuple[int, int], Any] = {}
        if self.orthogonality_strength != 0.0 and len(self.states) > 1:
            for i in range(len(self.states)):
                for j in range(i + 1, len(self.states)):
                    with region(
                        f"orthogonality[{i},{j}]", category="neuralqx.gradient"
                    ):
                        stats, pair_grad = fidelity_expect_and_grad_joint(
                            self.states[i],
                            self.states[j],
                        )
                    overlaps[(i, j)] = stats
                    gradients[i] = _tree_add_scaled(
                        gradients[i],
                        pair_grad["i"],
                        self.orthogonality_strength,
                    )
                    gradients[j] = _tree_add_scaled(
                        gradients[j],
                        pair_grad["j"],
                        self.orthogonality_strength,
                    )

        updates = []
        for index, (state, gradient) in enumerate(
            zip(self.states, gradients, strict=True)
        ):
            with region(
                f"state[{index}]/preconditioner", category="neuralqx.optimizer"
            ):
                update = self.preconditioner(
                    state,
                    gradient,
                    step=self.step_count,
                    samples=state.samples,
                )
            updates.append(cast_gradient_like_parameters(update, state.parameters))

        self._last_energies = energies
        self._last_overlaps = overlaps
        self._loss_grad = gradients
        return _sum_independent_stats(energies), updates

    def update_parameters(self, update: Any) -> None:
        """Apply each optimizer update while retaining state-indexed trace regions."""
        new_optimizer_states = []
        new_parameters = []
        for idx, (state, state_update) in enumerate(
            zip(self.states, update, strict=True)
        ):
            with region(f"state[{idx}]/update", category="neuralqx.optimizer"):
                opt_state, parameters = apply_optax_update(
                    self.optimizer,
                    self.optimizer_states[idx],
                    state.parameters,
                    state_update,
                    worker_layout=getattr(state, "_operator_layout", None),
                )
            new_optimizer_states.append(opt_state)
            new_parameters.append(parameters)
        # A later state's optimizer can reject an update. Compute all proposals
        # before committing the parameters and momentum histories together.
        for state, parameters in zip(self.states, new_parameters, strict=True):
            state.parameters = parameters
        self._optimizer_states = new_optimizer_states

    def estimate(self, observables: dict[str, Any] | None = None) -> dict[str, Any]:
        """Estimate each named observable with a separate region for every state."""
        if observables is None:
            return {}
        estimates = {}
        with region("observables", category="neuralqx.driver"):
            for name, operator in observables.items():
                label = name[:160] if isinstance(name, str) else type(name).__name__
                values = []
                for index, state in enumerate(self.states):
                    with region(
                        f"state[{index}]/observable/{label}",
                        category="neuralqx.observable",
                    ):
                        values.append(state.expect(operator))
                estimates[name] = values
        return estimates

    def _log_additional_data(self, log_data: dict[str, Any]) -> None:
        super()._log_additional_data(log_data)
        for idx, stats in enumerate(self._last_energies):
            log_data[f"{self.loss_name}/state_{idx}"] = stats
        for (i, j), stats in self._last_overlaps.items():
            log_data[f"orthogonality/{i}_{j}"] = stats

    def _default_store_history(
        self, *, has_callbacks: bool, has_observables: bool
    ) -> bool:
        del has_callbacks, has_observables
        return True

    def __repr__(self) -> str:
        return (
            f"MultiVMCDriver(step_count={self.step_count}, n_states={len(self.states)})"
        )


def fidelity_expect_and_grad_joint(state_i: Any, state_j: Any) -> tuple[Stats, Any]:
    r"""Estimate squared normalized overlap and its physical parameter gradients.

    Independent configurations from each state are paired up to the shorter
    batch length. The numerator and Born normalization are divided by the
    joint sampling density. Explicit importance measures, including operator
    blurring, take precedence over the sampler's ``machine_pow``.

    Sampling densities are held fixed during differentiation. Both physical
    numerator and normalization derivatives are included, so the objective
    remains $|\langle\psi_i|\psi_j\rangle|^2/(Z_i Z_j)$ for non-Born
    proposals as well. Each proposal must cover its state's Born support.

    Args:
        state_i: First variational state with its current sample batch and
            framework variables. Importance batches must carry their density.
        state_j: Second variational state on the same Hilbert space. Its
            configurations must be sampled independently of the first state.

    Returns:
        A pair containing overlap statistics and a gradient dictionary with
        keys ``i`` and ``j``. Error bars describe the ratio estimator's
        influence values, grouped at joint chain boundaries. With unequal
        chain lengths the final partial group contributes to the error bar,
        and split R-hat is unavailable for that ragged layout.
        Self-normalization introduces the usual finite-batch
        ratio bias for nonconstant weights. Ordinary Born batches recover the
        unweighted paired estimator and its gradient.

    Raises:
        ValueError: Hilbert spaces differ, a batch is empty, or an explicit
            importance batch has no matching density information.
    """
    if state_i.hilbert != state_j.hilbert:
        raise NeuralqxValueError(
            "Orthogonality penalties require matching Hilbert spaces."
        )
    sigma_i = state_i.samples
    sigma_j = state_j.samples
    measure_i = state_i.sampling_measure_for(sigma_i)
    measure_j = state_j.sampling_measure_for(sigma_j)
    layout = None
    if (state_i.chunk_size or state_j.chunk_size) and sigma_i.size == sigma_j.size:
        # Both models evaluate both batches. Only pin matching work layouts,
        # leaving truncation of unequal chains and placement changes to JAX.
        variables = (
            state_i.parameters,
            state_i.model_state,
            state_j.parameters,
            state_j.model_state,
        )
        work = model_work_layout(sigma_i, variables)
        if work is not None and work == model_work_layout(sigma_j, variables):
            layout = work
    return _fidelity_expect_and_grad_joint_kernel(
        state_i.apply_variables_kernel,
        state_i.merge_variables_kernel,
        state_j.apply_variables_kernel,
        state_j.merge_variables_kernel,
        state_i.parameters,
        state_i.model_state,
        state_j.parameters,
        state_j.model_state,
        sigma_i,
        sigma_j,
        state_i.hilbert.size,
        state_i.machine_pow,
        state_j.machine_pow,
        state_i.chunk_size,
        state_j.chunk_size,
        None if measure_i is None else measure_i.log_density,
        None if measure_j is None else measure_j.log_density,
        layout=layout,
    )


@partial(
    jax.jit,
    static_argnames=(
        "apply_i",
        "merge_i",
        "apply_j",
        "merge_j",
        "hilbert_size",
        "chunk_size_i",
        "chunk_size_j",
        "layout",
    ),
)
def _fidelity_expect_and_grad_joint_kernel(
    apply_i: Any,
    merge_i: Any,
    apply_j: Any,
    merge_j: Any,
    params_i: Any,
    model_state_i: Any,
    params_j: Any,
    model_state_j: Any,
    sigma_i: Any,
    sigma_j: Any,
    hilbert_size: int,
    machine_pow_i: Any,
    machine_pow_j: Any,
    chunk_size_i: int | None,
    chunk_size_j: int | None,
    log_density_i: Any | None = None,
    log_density_j: Any | None = None,
    *,
    layout=None,
) -> tuple[Stats, Any]:
    flat_i, shape_i = flatten_samples(sigma_i, hilbert_size)
    flat_j, shape_j = flatten_samples(sigma_j, hilbert_size)
    n_samples = min(flat_i.shape[0], flat_j.shape[0])
    if n_samples == 0:
        raise NeuralqxValueError(
            "Orthogonality penalties require nonempty sample batches."
        )
    flat_i = flat_i[:n_samples]
    flat_j = flat_j[:n_samples]
    if log_density_i is not None:
        log_density_i = jnp.asarray(log_density_i).reshape(-1)[:n_samples]
    if log_density_j is not None:
        log_density_j = jnp.asarray(log_density_j).reshape(-1)[:n_samples]
    parameters = {"i": params_i, "j": params_j}

    def logpsi_i(params: Any, states: Any) -> jax.Array:
        variables = merge_i(params, model_state_i)
        return apply_batched(
            apply_i, variables, states, chunk_size=chunk_size_i, layout=layout
        )

    def logpsi_j(params: Any, states: Any) -> jax.Array:
        variables = merge_j(params, model_state_j)
        return apply_batched(
            apply_j, variables, states, chunk_size=chunk_size_j, layout=layout
        )

    def objective_for_params(params: Any):
        li_x = logpsi_i(params["i"], flat_i)
        li_y = logpsi_i(params["i"], flat_j)
        lj_x = logpsi_j(params["j"], flat_i)
        lj_y = logpsi_j(params["j"], flat_j)
        density_i = (
            jnp.asarray(machine_pow_i) * li_x.real
            if log_density_i is None
            else log_density_i
        )
        density_j = (
            jnp.asarray(machine_pow_j) * lj_y.real
            if log_density_j is None
            else log_density_j
        )
        density = jax.lax.stop_gradient(density_i + density_j)

        # Form amplitude products before division by the proposal density.
        # Ratios of wavefunctions would create 0 * inf at sampled nodes.
        log_numerator = jnp.conj(li_x) + lj_x + jnp.conj(lj_y) + li_y - density
        log_denominator = 2 * li_x.real + 2 * lj_y.real - density
        shift = jax.lax.stop_gradient(
            jnp.maximum(jnp.max(log_numerator.real), jnp.max(log_denominator))
        )
        shift = jnp.where(jnp.isfinite(shift), shift, 0)
        numerator = jnp.exp(log_numerator - shift).real
        denominator = jnp.exp(log_denominator - shift)
        return jnp.sum(numerator) / jnp.sum(denominator), (numerator, denominator)

    objective, pullback, (numerator, denominator) = neuralqx_vjp(
        objective_for_params, parameters, conjugate=True, has_aux=True
    )
    gradient = pullback(jnp.ones_like(objective))[0]
    # Paired draws on either side of a boundary are independent only when
    # both states begin a new chain there. The model still sees flat rows.
    if len(shape_i) > 1 and len(shape_j) > 1:
        group_size = lcm(prod(shape_i[1:]), prod(shape_j[1:]))
        groups, tail = divmod(n_samples, group_size)
        if not tail:
            numerator = numerator.reshape((groups, group_size))
            denominator = denominator.reshape((groups, group_size))
        elif groups:
            # There is no single time axis through several independent
            # groups. Only use the moments here and estimate the uncertainty
            # from the independent group sums, including the shorter tail.
            stats = WeightedLocalEstimators(numerator, denominator).to_stats(
                method="iid"
            )
            centered = numerator - stats.mean * denominator
            whole = centered[:-tail].reshape((groups, group_size)).sum(axis=1)
            # Weight each independent group's influence by its actual draw count.
            error = jnp.sqrt(jnp.sum(whole**2) + centered[-tail:].sum() ** 2)
            error = error / denominator.sum()
            variance = stats.variance
            tau = jnp.where(
                (variance > 0) & (error > 0),
                n_samples * error**2 / jnp.where(variance > 0, 2 * variance, 1),
                jnp.nan,
            )
            return stats.replace(error_of_mean=error, tau_int=tau), gradient
    return WeightedLocalEstimators(numerator, denominator).to_stats(), gradient


def _tree_add_scaled(left: Any, right: Any, scale: float) -> Any:
    return jax.tree_util.tree_map(lambda a, b: a + scale * b, left, right)


def _sum_independent_stats(stats: list[Any]) -> Stats:
    means = [jnp.asarray(stat.mean) for stat in stats]
    variances = [jnp.asarray(getattr(stat, "variance", jnp.nan)) for stat in stats]
    errors = [jnp.asarray(getattr(stat, "error_of_mean", 0.0)) for stat in stats]
    n_samples = [jnp.asarray(getattr(stat, "n_samples", 0)) for stat in stats]
    return Stats(
        mean=sum(means),
        variance=sum(variances),
        error_of_mean=jnp.sqrt(sum(error**2 for error in errors)),
        n_samples=jnp.min(jnp.stack(n_samples)) if n_samples else jnp.asarray(0),
        r_hat=jnp.asarray(jnp.nan),
    )


MultiStateVMC = MultiVMCDriver


__all__ = [
    "MultiStateVMC",
    "MultiVMCDriver",
    "fidelity_expect_and_grad_joint",
]
