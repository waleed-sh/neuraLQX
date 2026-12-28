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


"""Metropolis-Hastings sampler implementation."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import Any

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.hilbert.random.dispatch import _check_rejection
from neuralqx.hilbert.su2 import SU2GaugeInvariantHilbert
from neuralqx.hilbert.u1 import U1GaugeInvariantHilbert
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.sharding import sample_mesh
from neuralqx.jax.sharding.placement import model_layout
from neuralqx.jax.sharding.placement import place_operands
from neuralqx.jax.sharding.placement import place_shared
from neuralqx.profile._instrumentation import instrument
from neuralqx.sampler._samples import n_batches as resolve_n_batches
from neuralqx.sampler._samples import n_chains_per_device as resolve_n_chains_per_device
from neuralqx.sampler._samples import resolve_n_chains
from neuralqx.sampler.base import AbstractSampler
from neuralqx.sampler.metropolis.kernel import ensure_finite_support
from neuralqx.sampler.metropolis.kernel import sample_chain
from neuralqx.sampler.metropolis.kernel import sample_next
from neuralqx.sampler.metropolis.runtime import draw_initial_states
from neuralqx.sampler.metropolis.runtime import initialize_sharded_rule_state
from neuralqx.sampler.metropolis.runtime import initialize_sharded_state_arrays
from neuralqx.sampler.metropolis.runtime import random_state_sharded
from neuralqx.sampler.metropolis.runtime import reset_sharded
from neuralqx.sampler.metropolis.runtime import sample_chain_sharded
from neuralqx.sampler.metropolis.runtime import use_sample_shard_map
from neuralqx.sampler.metropolis.validation import assert_sample_shape
from neuralqx.sampler.metropolis.validation import ensure_metropolis_state
from neuralqx.sampler.metropolis.validation import validate_rule_for_hilbert
from neuralqx.sampler.rules import AbstractTransitionRule
from neuralqx.sampler.rules import ExchangeRule
from neuralqx.sampler.rules import LocalRule
from neuralqx.sampler.rules import SU2MetropolisRule
from neuralqx.sampler.rules import U1GaugeRule
from neuralqx.sampler.state import AbstractSamplerState
from neuralqx.sampler.state import MetropolisSamplerState
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError
from neuralqx.utils.struct import field


class MetropolisSampler(AbstractSampler):
    """Metropolis-Hastings chains with a Hilbert-aware default proposal.

    With no explicit ``rule``, a ``U1GaugeInvariantHilbert`` uses
    ``U1GaugeRule`` to update independent charges and reconstruct dependent
    edges. A ``SU2GaugeInvariantHilbert`` uses ``SU2MetropolisRule`` with its
    default mixture of spin and intertwiner proposals and their Hastings
    corrections. Other spaces use ``LocalRule``. An explicitly supplied,
    compatible rule takes precedence. Generic ``ExchangeRule`` is rejected on
    SU(2) spaces because flat swaps do not enforce channel admissibility.
    ``MetropolisU1Gauge`` and ``MetropolisSU2`` expose
    the corresponding proposal settings when customization is needed.

    Each stored configuration follows ``sweep_size`` attempted proposals per
    chain. The chain loop and batched transitions run in compiled JAX kernels.
    """

    # Rules are Structs. Let their own fields determine the compilation
    # signature. Wrapping the whole rule as opaque would specialize every
    # chain executable on the identity of a freshly constructed rule.
    rule: AbstractTransitionRule | None = field(default=None, serialize=False)
    """Proposal rule, selected from the Hilbert space type when omitted.

    Rules with the same type and static settings can reuse a compiled chain.
    Array leaves remain dynamic and opaque callbacks retain their identity.
    """

    sweep_size: int | None = field(static=True, default=None)
    """Attempts per stored configuration, defaulting to the flat Hilbert size."""

    reset_chains: bool = field(static=True, default=False)
    """Whether resetting the sampler also redraws the chain configurations."""

    n_chains: int | None = field(static=True, default=None)
    """Total number of independent Markov chains across sampling groups."""

    n_chains_per_device: int | None = field(static=True, default=None)
    """Chains per sampling group, as an alternative to the total chain count.

    A group is one device without tensor parallelism. With tensor parallelism,
    cooperating tensor workers share these chains and do not multiply their
    count. Independent sample and operator groups can each run their own chains.
    """

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.rule is None:
            if isinstance(self.hilbert, U1GaugeInvariantHilbert):
                rule = U1GaugeRule()
            elif isinstance(self.hilbert, SU2GaugeInvariantHilbert):
                rule = SU2MetropolisRule()
            else:
                rule = LocalRule()
            object.__setattr__(self, "rule", rule)
        if not isinstance(self.rule, AbstractTransitionRule):
            raise NeuralqxTypeError(
                f"rule must be an AbstractTransitionRule; got {type(self.rule).__name__}."
            )
        if isinstance(self.hilbert, SU2GaugeInvariantHilbert) and isinstance(
            self.rule, ExchangeRule
        ):
            raise NeuralqxValueError(
                "ExchangeRule swaps flat entries without enforcing SU(2) channel "
                "admissibility. Use SU2ExchangeRule, or enable the fifth proposal "
                "weight in MetropolisSU2 for a mixture that also changes spins."
            )
        validate_rule_for_hilbert(self.rule, self.hilbert.size)
        if isinstance(self.rule, U1GaugeRule):
            self.rule.validate_hilbert(self.hilbert)
        if not isinstance(self.reset_chains, bool):
            raise NeuralqxTypeError("reset_chains must be a boolean.")

        sweep_size = (
            self.hilbert.size if self.sweep_size is None else int(self.sweep_size)
        )
        if sweep_size <= 0:
            raise NeuralqxValueError("sweep_size must be positive.")

        n_chains = resolve_n_chains(
            n_chains=self.n_chains,
            n_chains_per_device=self.n_chains_per_device,
            sample_sharding=self.sample_sharding_enabled,
            device_count=self.sample_device_count,
        )
        n_chains_per_device = resolve_n_chains_per_device(
            n_chains=n_chains,
            sample_sharding=self.sample_sharding_enabled,
            device_count=self.sample_device_count,
        )
        object.__setattr__(self, "sweep_size", sweep_size)
        object.__setattr__(self, "n_chains", n_chains)
        object.__setattr__(self, "n_chains_per_device", n_chains_per_device)
        # Direct sampler users do not necessarily construct a VariationalState.
        layout = model_layout()
        if layout is not None:
            object.__setattr__(
                self, "machine_pow", place_shared(self.machine_pow, layout)
            )
            object.__setattr__(self, "rule", place_shared(self.rule, layout))

    def replace(self, **updates: Any) -> MetropolisSampler:
        """Copy the sampler, accepting either chain-count convention."""
        # Both counts are stored after initialization, but the constructor
        # accepts only one. Preserve the total unless the caller selects the
        # per-device convention, and let validation reject conflicting updates.
        if "n_chains_per_device" in updates:
            updates.setdefault("n_chains", None)
        else:
            updates["n_chains_per_device"] = None
        return super().replace(**updates)

    @property
    def n_batches(self) -> int:
        return resolve_n_batches(
            n_chains=int(self.n_chains),
            sample_sharding=self.sample_sharding_enabled,
            device_count=self.sample_device_count,
        )

    @instrument("sampler.initialize", detail="developer", category="neuralqx.sampling")
    def _init_state(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        key: jax.Array,
    ) -> MetropolisSamplerState:
        if jax.device_count() > 1:
            parameters = place_operands(parameters, model_layout())
        if use_sample_shard_map(self):
            return self._init_state_sharded(apply_fn, parameters, key)
        state, success = self._init_state_local(apply_fn, parameters, key)
        _check_rejection(success)
        return state

    @partial(jax.jit, static_argnames=("apply_fn",))
    def _init_state_local(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        key: jax.Array,
    ) -> tuple[MetropolisSamplerState, jax.Array | None]:
        key_state, key_rule, key_random = jax.random.split(key, 3)
        sigma = place_sample_batch(
            jnp.zeros((self.n_batches, self.hilbert.size), dtype=self.dtype)
        )
        log_prob = place_sample_batch(
            jnp.full((self.n_batches,), -jnp.inf, dtype=jnp.float64)
        )
        state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=key_state,
            rule_state=self.rule.init_state(self, apply_fn, parameters, key_rule),
            n_steps=jnp.zeros((), dtype=jnp.int32),
            n_accepted_per_chain=place_sample_batch(
                jnp.zeros((self.n_batches,), dtype=jnp.int32)
            ),
        )
        if self.reset_chains:
            return state, None
        sigma, success = draw_initial_states(
            self, apply_fn, parameters, state, key_random
        )
        assert_sample_shape(sigma, self.n_batches, self.hilbert.size)
        return state.replace(sigma=place_sample_batch(sigma)), success

    def _init_state_sharded(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        key: jax.Array,
    ) -> MetropolisSamplerState:
        sigma, log_prob, accepted, rng, key_rule, key_random = (
            initialize_sharded_state_arrays(
                self,
                key,
            )
        )
        rule_state, per_chain = initialize_sharded_rule_state(
            self, apply_fn, parameters, key_rule
        )
        state = MetropolisSamplerState(
            sigma=sigma,
            log_prob=log_prob,
            rng=rng,
            rule_state=rule_state,
            _rule_state_layouts=per_chain,
            # A completed chain returns a replicated count. Start with that
            # placement so the first and all later resets share a signature.
            n_steps=jnp.zeros(
                (),
                dtype=jnp.int32,
                device=NamedSharding(sample_mesh(), PartitionSpec()),
            ),
            n_accepted_per_chain=accepted,
        )
        if self.reset_chains:
            return state
        sigma = random_state_sharded(self, apply_fn, parameters, state, key_random)
        return state.replace(sigma=sigma)

    @instrument("sampler.reset", detail="developer", category="neuralqx.sampling")
    def _reset(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: AbstractSamplerState,
    ) -> MetropolisSamplerState:
        if jax.device_count() > 1:
            parameters = place_operands(parameters, model_layout())
        if use_sample_shard_map(self):
            return reset_sharded(
                self,
                apply_fn,
                parameters,
                ensure_metropolis_state(state),
            )
        state, success = self._reset_local(apply_fn, parameters, state)
        _check_rejection(success)
        return state

    @partial(jax.jit, static_argnames=("apply_fn",))
    def _reset_local(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: AbstractSamplerState,
    ) -> tuple[MetropolisSamplerState, jax.Array | None]:
        state = ensure_metropolis_state(state)
        rng = state.rng
        success = None
        if self.reset_chains:
            rng, key = jax.random.split(rng)
            sigma, success = draw_initial_states(self, apply_fn, parameters, state, key)
            assert_sample_shape(sigma, self.n_batches, self.hilbert.size)
            sigma = place_sample_batch(sigma)
        else:
            sigma = place_sample_batch(jnp.asarray(state.sigma))

        log_prob = self._evaluate_log_probability(apply_fn, parameters, sigma)
        state = state.replace(
            sigma=sigma,
            log_prob=place_sample_batch(log_prob),
            rng=rng,
            rule_state=self.rule.reset(self, apply_fn, parameters, state),
            n_steps=jnp.zeros_like(state.n_steps),
            n_accepted_per_chain=place_sample_batch(
                jnp.zeros_like(state.n_accepted_per_chain)
            ),
        )
        return state, success

    def sample_next(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: MetropolisSamplerState,
    ) -> tuple[MetropolisSamplerState, tuple[jax.Array, jax.Array]]:
        """Sample one stored chain point after ``sweep_size`` proposals."""
        if jax.device_count() > 1:
            parameters = place_operands(parameters, model_layout())
        if use_sample_shard_map(self):
            (samples, logs), following = sample_chain_sharded(
                self, apply_fn, parameters, state, chain_length=1
            )
            # A static squeeze avoids materialising an index on a single device.
            return following, (samples.squeeze(1), logs.squeeze(1))
        return self._sample_next(apply_fn, parameters, state)

    def _sample_next(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: MetropolisSamplerState,
    ) -> tuple[MetropolisSamplerState, tuple[jax.Array, jax.Array]]:
        state = ensure_finite_support(self, apply_fn, parameters, state)
        return sample_next(self, apply_fn, parameters, state)

    @instrument(
        "sampler.chain_dispatch", detail="developer", category="neuralqx.sampling"
    )
    def _sample_chain(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: AbstractSamplerState,
        chain_length: int,
        *,
        return_log_probabilities: bool = False,
        discard: int = 0,
    ):
        if jax.device_count() > 1:
            parameters = place_operands(parameters, model_layout())
        if use_sample_shard_map(self):
            (samples, log_probabilities), state = sample_chain_sharded(
                self,
                apply_fn,
                parameters,
                ensure_metropolis_state(state),
                int(chain_length),
                discard=discard,
                return_log_probabilities=return_log_probabilities,
            )
            if return_log_probabilities:
                return (samples, log_probabilities), state
            return samples, state
        return self._sample_chain_local(
            apply_fn,
            parameters,
            state,
            chain_length,
            return_log_probabilities=return_log_probabilities,
            discard=discard,
        )

    @partial(
        jax.jit,
        static_argnames=(
            "apply_fn",
            "chain_length",
            "return_log_probabilities",
            "discard",
        ),
    )
    def _sample_chain_local(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        state: AbstractSamplerState,
        chain_length: int,
        *,
        return_log_probabilities: bool = False,
        discard: int = 0,
    ):
        state = ensure_metropolis_state(state)
        state, (samples, log_probabilities) = sample_chain(
            self,
            apply_fn,
            parameters,
            state,
            int(chain_length),
            discard=discard,
        )
        if return_log_probabilities:
            return (samples, log_probabilities), state
        return samples, state

    def _evaluate_log_probability(
        self,
        apply_fn: Callable[[Any, jax.Array], jax.Array],
        parameters: Any,
        sigma: jax.Array,
    ) -> jax.Array:
        out = self.log_probability(apply_fn, parameters, sigma)
        expected = (int(sigma.shape[0]),)
        if out.shape != expected:
            raise NeuralqxValueError(
                "apply_fn must return one scalar per chain; "
                f"got shape {out.shape}, expected {expected}."
            )
        return out


__all__ = ["MetropolisSampler"]
