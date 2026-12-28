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


"""Execution helpers for local and sample-sharded Metropolis samplers."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.hilbert.random.dispatch import _check_rejection
from neuralqx.hilbert.random.dispatch import _random_state_with_status
from neuralqx.hilbert.space import DiscreteHilbertSpace
from neuralqx.jax.shard_map import shard_map
from neuralqx.jax.sharding import can_shard_samples
from neuralqx.jax.sharding import make_sample_zeros
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.sharding import sample_mesh
from neuralqx.jax.sharding import sample_partition_count
from neuralqx.jax.sharding import sample_partition_spec
from neuralqx.jax.sharding import shard_sample_keys
from neuralqx.sampler.metropolis.kernel import check_finite_support
from neuralqx.sampler.metropolis.kernel import repair_finite_support
from neuralqx.sampler.metropolis.kernel import scan_chain
from neuralqx.sampler.rules.base import AbstractTransitionRule
from neuralqx.sampler.rules.exchange import ExchangeRule
from neuralqx.sampler.rules.exchange.kernel import exchange_batch_spmd
from neuralqx.sampler.rules.exchange.kernel import validate_exchange
from neuralqx.sampler.rules.functional import FunctionalRule
from neuralqx.sampler.state import MetropolisSamplerState
from neuralqx.sampler.state import per_chain_rule_layouts
from neuralqx.utils.errors import NeuralqxRuntimeError


class LocalBatchSamplerView:
    """Sampler view whose ``n_batches`` is local to one sample shard."""

    def __init__(self, sampler: Any, n_batches: int, *, rule: Any | None = None):
        self._sampler = sampler
        self._n_batches = int(n_batches)
        self._rule = rule

    @property
    def n_batches(self) -> int:
        return self._n_batches

    @property
    def rule(self) -> Any:
        return self._sampler.rule if self._rule is None else self._rule

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sampler, name)


class ShardedExchangeRuleView:
    """Runtime exchange rule with replicated metadata passed through shard-map."""

    def __init__(
        self,
        *,
        site_i: jax.Array,
        site_j: jax.Array,
        incident_clusters: jax.Array,
        incident_valid: jax.Array,
        probabilities: Any | None,
    ):
        self.site_i = site_i
        self.site_j = site_j
        self.incident_clusters = incident_clusters
        self.incident_valid = incident_valid
        self.probabilities = probabilities

    def transition(self, sampler, apply_fn, parameters, sampler_state, key, sigma):
        del apply_fn, parameters, sampler_state
        proposed, correction = exchange_batch_spmd(
            site_i=self.site_i,
            site_j=self.site_j,
            incident_clusters=self.incident_clusters,
            incident_valid=self.incident_valid,
            probabilities=self.probabilities,
            key=key,
            sigma=sigma,
        )
        return validate_exchange(sampler.hilbert, sigma, proposed, correction)


def use_sample_shard_map(sampler: Any) -> bool:
    """Return whether this sampler should use explicit sample shard-map execution."""
    return can_shard_samples(int(sampler.n_chains), ndim=1)


def _check_sharded_support(apply_fn, supported, mesh):
    if not getattr(apply_fn, "has_projector", True):
        return
    # Each chain group has finished its bounded search. Reduce the flags before
    # leaving device code so a failure on one partition is visible everywhere.
    success = jnp.all(supported)
    if jax.process_count() == 1:
        check_finite_support(success)
    else:
        # A callback in an automatically partitioned jit runs only on rank zero.
        # Give each rank the same verdict in a separate, fully manual shard_map.
        jax.shard_map(
            check_finite_support,
            mesh=mesh,
            in_specs=PartitionSpec(),
            out_specs=None,
        )(success)


def initialize_sharded_state_arrays(sampler: Any, key: jax.Array):
    """Create sharded empty state arrays and per-shard RNG keys."""
    partitions = sample_partition_count(1)
    key_state, key_rule, key_random = jax.random.split(key, 3)
    sigma = make_sample_zeros((sampler.n_batches, sampler.hilbert.size), sampler.dtype)
    log_prob = make_sample_zeros((sampler.n_batches,), jnp.float64) - jnp.inf
    accepted = make_sample_zeros((sampler.n_batches,), jnp.int32)
    rng = shard_sample_keys(key_state, partitions)
    return sigma, log_prob, accepted, rng, key_rule, key_random


def initialize_sharded_rule_state(sampler, apply_fn, parameters, key):
    """Initialize rule data and retain chain ownership during an outer JIT trace."""
    initialize = partial(sampler.rule.init_state, sampler, apply_fn)
    rule_state = initialize(parameters, key)
    leaves, structure = jax.tree.flatten(rule_state)
    if not any(
        isinstance(x, jax.core.Tracer) and x.ndim and x.shape[0] == sampler.n_chains
        for x in leaves
    ):
        return rule_state, ()
    # When jit wraps initialization itself, Auto-mesh tracers hide the layout.
    # Inspect the initializer's compiled output contract without running it or
    # advancing the PRNG. A shared lookup table may also have n_chains rows.
    layouts = jax.jit(initialize).lower(parameters, key).compile().output_shardings
    leading = NamedSharding(_sample_mesh_or_error(), sample_partition_spec(1))
    return rule_state, per_chain_rule_layouts(
        leaves, structure.flatten_up_to(layouts), leading, sampler.n_chains
    )


def _place_rule_state(state, rule_state, mesh):
    if rule_state is None or jax.tree.structure(rule_state) != jax.tree.structure(
        state.rule_state
    ):
        return rule_state
    # A reset can fill a buffer with a constant. Preserve both the independent
    # chains and any tensor-partitioned features inside each chain's buffer.
    return jax.tree.map(
        lambda spec, value: (
            jax.lax.with_sharding_constraint(value, NamedSharding(mesh, spec))
            if spec
            else value
        ),
        state.rule_state_partition_specs(),
        rule_state,
        is_leaf=lambda x: isinstance(x, PartitionSpec),
    )


def ensure_sharded_state(state: MetropolisSamplerState) -> MetropolisSamplerState:
    """Place state arrays and promote scalar RNGs for sample shard-map execution."""
    partitions = sample_partition_count(1)
    rng = state.rng
    if getattr(rng, "ndim", None) == 0:
        rng = shard_sample_keys(rng, partitions)
    return state.replace(
        sigma=place_sample_batch(jnp.asarray(state.sigma)),
        log_prob=place_sample_batch(jnp.asarray(state.log_prob)),
        rng=rng,
        n_accepted_per_chain=place_sample_batch(
            jnp.asarray(state.n_accepted_per_chain)
        ),
    )


def draw_initial_states(
    sampler, apply_fn, parameters, state, key, *, sharded=False
) -> tuple[jax.Array, jax.Array | None]:
    """Keep the default Hilbert draw pure while respecting custom initializers."""
    rule, space = sampler.rule, sampler.hilbert
    local_draw = type(rule).random_state_local
    default_local = local_draw is AbstractTransitionRule.random_state_local or (
        local_draw is FunctionalRule.random_state_local and rule.random_state_fn is None
    )
    if (
        default_local
        and (sharded or type(rule).random_state is AbstractTransitionRule.random_state)
        and type(space).random_state is DiscreteHilbertSpace.random_state
    ):
        sigma, success = _random_state_with_status(
            space, key, sampler.n_batches, dtype=sampler.dtype
        )
        if sharded and success is not None:
            # One flag per sample partition. Reduce outside the manual map so
            # predicates can be invariant on any subset of the work axes.
            success = success[None]
        return sigma, success

    draw = rule.random_state_local if sharded else rule.random_state
    return jnp.asarray(draw(sampler, apply_fn, parameters, state, key)), None


def _check_sharded_rejection(success, mesh):
    if success is None:
        return
    if jax.process_count() > 1 and isinstance(success, jax.core.Tracer):
        # Under an outer jit the replicated verdict must be checked on every
        # rank. Ordinary calls read the local replica directly.
        jax.shard_map(
            _check_rejection, mesh=mesh, in_specs=PartitionSpec(), out_specs=None
        )(success)
    else:
        _check_rejection(success)


def random_state_sharded(
    sampler: Any,
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    state: MetropolisSamplerState,
    key: jax.Array,
) -> jax.Array:
    """Generate initial chain states with one independent key per sample shard."""
    mesh = _sample_mesh_or_error()
    keys = shard_sample_keys(key, sample_partition_count(1))
    sigma, success = _random_state_sharded(
        sampler, apply_fn, parameters, state, keys, mesh=mesh
    )
    _check_sharded_rejection(success, mesh)
    return sigma


@partial(jax.jit, static_argnames=("apply_fn", "mesh"))
def _random_state_sharded(sampler, apply_fn, parameters, state, keys, *, mesh):
    # Keep seeds and chain buffers as inputs to a reusable per-mesh program.

    def local_random_state(
        sigma,
        log_prob,
        local_rng,
        rule_state,
        n_steps,
        accepted,
        params,
    ):
        local_key = local_rng[0]
        local_sampler = LocalBatchSamplerView(sampler, sigma.shape[0])
        local_state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=local_key,
            rule_state=rule_state,
            n_steps=n_steps,
            n_accepted_per_chain=accepted,
        )
        return draw_initial_states(
            local_sampler, apply_fn, params, local_state, local_key, sharded=True
        )

    mapped = shard_map(
        local_random_state,
        mesh=mesh,
        in_specs=(
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            PartitionSpec(),
        ),
        out_specs=(sample_partition_spec(2), sample_partition_spec(1)),
    )
    sigma, success = mapped(
        state.sigma,
        state.log_prob,
        keys,
        state.rule_state,
        state.n_steps,
        state.n_accepted_per_chain,
        parameters,
    )
    return sigma, None if success is None else jnp.all(success)


def reset_sharded(
    sampler: Any,
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    state: MetropolisSamplerState,
) -> MetropolisSamplerState:
    """Reset log-probabilities and counters using explicit sample shard-map."""
    mesh = _sample_mesh_or_error()
    state = ensure_sharded_state(state)
    state, success = _reset_sharded(sampler, apply_fn, parameters, state, mesh=mesh)
    _check_sharded_rejection(success, mesh)
    return state


@partial(jax.jit, static_argnames=("apply_fn", "mesh"))
def _reset_sharded(sampler, apply_fn, parameters, state, *, mesh):
    # The mesh is part of the executable key. Build the manual map while
    # tracing, so subsequent resets do not re-stage it for every VMC step.

    def local_reset(sigma, log_prob, rng, rule_state, n_steps, accepted, params):
        local_rng = rng[0]
        local_sampler = LocalBatchSamplerView(sampler, sigma.shape[0])
        local_state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=local_rng,
            rule_state=rule_state,
            n_steps=n_steps,
            n_accepted_per_chain=accepted,
        )
        success = None
        if sampler.reset_chains:
            local_rng, key = jax.random.split(local_rng)
            sigma, success = draw_initial_states(
                local_sampler, apply_fn, params, local_state, key, sharded=True
            )
        log_prob = local_sampler.log_probability(apply_fn, params, sigma)
        return sigma, log_prob, local_rng[None], jnp.zeros_like(accepted), success

    mapped = shard_map(
        local_reset,
        mesh=mesh,
        in_specs=(
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            PartitionSpec(),
        ),
        out_specs=(
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            sample_partition_spec(1),
            sample_partition_spec(1),
        ),
    )
    sigma, log_prob, rng, accepted, success = mapped(
        state.sigma,
        state.log_prob,
        state.rng,
        state.rule_state,
        state.n_steps,
        state.n_accepted_per_chain,
        parameters,
    )
    rule_state = sampler.rule.reset(sampler, apply_fn, parameters, state)
    state = state.replace(
        sigma=sigma,
        log_prob=log_prob,
        rng=rng,
        rule_state=_place_rule_state(state, rule_state, mesh),
        n_steps=jnp.zeros_like(state.n_steps),
        n_accepted_per_chain=accepted,
    )
    return state, None if success is None else jnp.all(success)


def sample_chain_sharded(
    sampler: Any,
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    state: MetropolisSamplerState,
    chain_length: int,
    *,
    discard: int = 0,
    return_log_probabilities: bool = True,
) -> tuple[tuple[jax.Array, jax.Array | None], MetropolisSamplerState]:
    """Run a fixed-length sample chain with explicit sample shard-map execution."""
    state = ensure_sharded_state(state)
    mesh = _sample_mesh_or_error()
    if isinstance(sampler.rule, ExchangeRule):
        return _sample_chain_sharded_exchange(
            sampler,
            apply_fn,
            parameters,
            state,
            chain_length,
            mesh=mesh,
            discard=discard,
            return_log_probabilities=return_log_probabilities,
        )
    return _sample_chain_sharded_generic(
        sampler,
        apply_fn,
        parameters,
        state,
        chain_length,
        mesh=mesh,
        discard=discard,
        return_log_probabilities=return_log_probabilities,
    )


@partial(
    jax.jit,
    static_argnames=(
        "apply_fn",
        "chain_length",
        "mesh",
        "discard",
        "return_log_probabilities",
    ),
)
def _sample_chain_sharded_generic(
    sampler: Any,
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    state: MetropolisSamplerState,
    chain_length: int,
    *,
    mesh,
    discard=0,
    return_log_probabilities=True,
) -> tuple[tuple[jax.Array, jax.Array | None], MetropolisSamplerState]:
    # Keep the complete chain inside one executable. Eager shard_map recreates
    # tracing/dispatch work on every sampling call, including after warmup.

    def local_sample_chain(sigma, log_prob, rng, rule_state, n_steps, accepted, params):
        local_sampler = LocalBatchSamplerView(sampler, sigma.shape[0])
        local_state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=rng[0],
            rule_state=rule_state,
            n_steps=n_steps,
            n_accepted_per_chain=accepted,
        )
        local_state = repair_finite_support(
            local_sampler, apply_fn, params, local_state
        )
        supported = jnp.all(jnp.isfinite(local_state.log_prob))[None]
        new_state, (samples, log_probabilities) = scan_chain(
            local_sampler,
            apply_fn,
            params,
            local_state,
            int(chain_length),
            discard=discard,
        )
        return (
            samples,
            log_probabilities,
            new_state.sigma,
            new_state.log_prob,
            new_state.rng[None],
            new_state.rule_state,
            new_state.n_steps,
            new_state.n_accepted_per_chain,
            supported,
        )

    mapped = shard_map(
        local_sample_chain,
        mesh=mesh,
        in_specs=(
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            PartitionSpec(),
        ),
        out_specs=(
            sample_partition_spec(3),
            sample_partition_spec(2),
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            sample_partition_spec(1),
        ),
    )
    (
        samples,
        log_probabilities,
        sigma,
        log_prob,
        rng,
        rule_state,
        n_steps,
        accepted,
        supported,
    ) = mapped(
        state.sigma,
        state.log_prob,
        state.rng,
        state.rule_state,
        state.n_steps,
        state.n_accepted_per_chain,
        parameters,
    )
    _check_sharded_support(apply_fn, supported, mesh)
    new_state = state.replace(
        sigma=sigma,
        log_prob=log_prob,
        rng=rng,
        rule_state=_place_rule_state(state, rule_state, mesh),
        n_steps=n_steps,
        n_accepted_per_chain=accepted,
    )
    return (samples, log_probabilities if return_log_probabilities else None), new_state


@partial(
    jax.jit,
    static_argnames=(
        "apply_fn",
        "chain_length",
        "mesh",
        "discard",
        "return_log_probabilities",
    ),
)
def _sample_chain_sharded_exchange(
    sampler: Any,
    apply_fn: Callable[[Any, jax.Array], jax.Array],
    parameters: Any,
    state: MetropolisSamplerState,
    chain_length: int,
    *,
    mesh,
    discard=0,
    return_log_probabilities=True,
) -> tuple[tuple[jax.Array, jax.Array | None], MetropolisSamplerState]:
    # Static weights must retain their host exponents until the kernel converts
    # them to relative log probabilities. A float32 transfer can erase a move.

    def local_sample_chain(
        sigma,
        log_prob,
        rng,
        rule_state,
        n_steps,
        accepted,
        params,
        site_i,
        site_j,
        incident_clusters,
        incident_valid,
    ):
        rule = ShardedExchangeRuleView(
            site_i=site_i,
            site_j=site_j,
            incident_clusters=incident_clusters,
            incident_valid=incident_valid,
            probabilities=sampler.rule.probabilities,
        )
        local_sampler = LocalBatchSamplerView(sampler, sigma.shape[0], rule=rule)
        local_state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=rng[0],
            rule_state=rule_state,
            n_steps=n_steps,
            n_accepted_per_chain=accepted,
        )
        local_state = repair_finite_support(
            local_sampler, apply_fn, params, local_state
        )
        supported = jnp.all(jnp.isfinite(local_state.log_prob))[None]
        new_state, (samples, log_probabilities) = scan_chain(
            local_sampler,
            apply_fn,
            params,
            local_state,
            int(chain_length),
            discard=discard,
        )
        return (
            samples,
            log_probabilities,
            new_state.sigma,
            new_state.log_prob,
            new_state.rng[None],
            new_state.rule_state,
            new_state.n_steps,
            new_state.n_accepted_per_chain,
            supported,
        )

    mapped = shard_map(
        local_sample_chain,
        mesh=mesh,
        in_specs=(
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(),
            PartitionSpec(),
        ),
        out_specs=(
            sample_partition_spec(3),
            sample_partition_spec(2),
            sample_partition_spec(2),
            sample_partition_spec(1),
            sample_partition_spec(1),
            state.rule_state_partition_specs(sample_partition_spec(1)),
            PartitionSpec(),
            sample_partition_spec(1),
            sample_partition_spec(1),
        ),
    )
    (
        samples,
        log_probabilities,
        sigma,
        log_prob,
        rng,
        rule_state,
        n_steps,
        accepted,
        supported,
    ) = mapped(
        state.sigma,
        state.log_prob,
        state.rng,
        state.rule_state,
        state.n_steps,
        state.n_accepted_per_chain,
        parameters,
        sampler.rule.site_i,
        sampler.rule.site_j,
        sampler.rule.incident_clusters,
        sampler.rule.incident_valid,
    )
    _check_sharded_support(apply_fn, supported, mesh)
    new_state = state.replace(
        sigma=sigma,
        log_prob=log_prob,
        rng=rng,
        rule_state=_place_rule_state(state, rule_state, mesh),
        n_steps=n_steps,
        n_accepted_per_chain=accepted,
    )
    return (samples, log_probabilities if return_log_probabilities else None), new_state


def _sample_mesh_or_error():
    mesh = sample_mesh()
    if mesh is None:
        raise NeuralqxRuntimeError(
            "Sample shard-map execution requires an active sample mesh."
        )
    return mesh


__all__ = [
    "LocalBatchSamplerView",
    "ensure_sharded_state",
    "initialize_sharded_state_arrays",
    "random_state_sharded",
    "reset_sharded",
    "sample_chain_sharded",
    "use_sample_shard_map",
]
