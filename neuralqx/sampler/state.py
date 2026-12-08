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


"""Sampler state containers."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.utils.struct import Struct
from neuralqx.utils.struct import StructABCMeta
from neuralqx.utils.struct import field


class AbstractSamplerState(Struct, metaclass=StructABCMeta):
    """Base class for sampler states."""


class MetropolisSamplerState(AbstractSamplerState):
    """State of a Metropolis-Hastings Markov chain ensemble."""

    sigma: Any
    log_prob: Any
    rng: jax.Array
    rule_state: Any = field(default=None)
    n_steps: Any = field(default_factory=lambda: jnp.zeros((), dtype=jnp.int32))
    n_accepted_per_chain: Any | None = field(default=None)
    _rule_state_layouts: tuple[PartitionSpec, ...] = field(
        static=True, default=(), kw_only=True, repr=False, serialize=False
    )

    def __post_init__(self) -> None:
        if self.n_accepted_per_chain is None:
            n_chains = int(jnp.asarray(self.sigma).shape[0])
            n_accepted_per_chain = jnp.zeros((n_chains,), dtype=jnp.int32)
        else:
            n_accepted_per_chain = jnp.asarray(self.n_accepted_per_chain)
        object.__setattr__(self, "n_accepted_per_chain", n_accepted_per_chain)
        leaves = jax.tree.leaves(self.rule_state)
        if (
            leaves
            and not isinstance(self.sigma, jax.core.Tracer)
            and not any(isinstance(leaf, jax.core.Tracer) for leaf in leaves)
        ):
            # Auto-mesh tracers omit physical layouts. Remember explicit chain
            # placement before a state is passed into a compiled sampling loop.
            layout = getattr(self.sigma, "sharding", None)
            per_chain = ()
            if isinstance(layout, NamedSharding) and layout.spec and layout.spec[0]:
                leading = NamedSharding(layout.mesh, PartitionSpec(layout.spec[0]))
                per_chain = per_chain_rule_layouts(
                    leaves,
                    [getattr(x, "sharding", None) for x in leaves],
                    leading,
                    self.sigma.shape[0],
                )
            object.__setattr__(self, "_rule_state_layouts", per_chain)

    def rule_state_partition_specs(self, chain_spec: PartitionSpec | None = None):
        """Return full rule layouts, or just chain ownership for the manual sampling axes."""
        if not self._rule_state_layouts:
            return PartitionSpec()
        layouts = self._rule_state_layouts
        if chain_spec is not None:
            layouts = tuple(chain_spec if spec else spec for spec in layouts)
        return jax.tree.structure(self.rule_state).unflatten(layouts)

    @property
    def n_accepted(self) -> jax.Array:
        """Total accepted proposals since the last reset."""
        return jnp.sum(jnp.asarray(self.n_accepted_per_chain))

    @property
    def acceptance(self) -> jax.Array | None:
        """Fraction of accepted proposals since the last reset."""
        n_steps = jnp.asarray(self.n_steps)
        accepted = self.n_accepted / n_steps
        return jnp.where(
            n_steps == 0, jnp.asarray(jnp.nan, dtype=accepted.dtype), accepted
        )


def per_chain_rule_layouts(leaves, layouts, leading, n_chains):
    """Keep the payload layout of buffers explicitly partitioned with the chains."""
    specs = []
    for leaf, layout in zip(leaves, layouts, strict=True):
        spec = PartitionSpec()
        if (
            getattr(leaf, "ndim", 0)
            and leaf.shape[0] == n_chains
            and isinstance(layout, NamedSharding)
            and layout.spec
        ):
            source = NamedSharding(layout.mesh, PartitionSpec(layout.spec[0]))
            if source.is_equivalent_to(leading, 1):
                spec = PartitionSpec(leading.spec[0], *layout.spec[1:])
        specs.append(spec)
    return tuple(specs) if any(specs) else ()


__all__ = ["AbstractSamplerState", "MetropolisSamplerState"]
