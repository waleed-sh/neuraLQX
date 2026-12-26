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


"""Bounded, vertex-local compilation and JAX lookup utilities."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from itertools import product

import jax.numpy as jnp
import numpy as np

from neuralqx.hilbert.su2 import SU2GaugeInvariantHilbert
from neuralqx.operator import ComputationalOperator
from neuralqx.operator.prebuilt.utils.graph import orientation_sign
from neuralqx.utils.errors import NeuralqxMemoryError
from neuralqx.utils.errors import NeuralqxOverflowError
from neuralqx.utils.errors import NeuralqxTypeError
from neuralqx.utils.errors import NeuralqxValueError

from ._recoupling import paths
from ._recoupling import stored_channels


def recompile(instance, updates):
    """Replace constructor parameters without restoring stale compiled fields."""
    parameters = {
        name: getattr(instance, name)
        for name, spec in type(instance).__struct_fields__.items()
        if spec.init
    }
    if set(updates) - parameters.keys():
        raise NeuralqxTypeError(
            "Only constructor parameters can be replaced on a compiled SU(2) operator."
        )
    parameters.update(updates)
    return type(instance)(**parameters)


class SU2Operator(ComputationalOperator):
    """Computational operator whose local tables follow its constructor data."""

    def replace(self, **updates):
        """Construct an operator with updated arguments and rebuild its local data.

        Args:
            **updates: Constructor arguments to replace. Omitted arguments
                retain their current values.

        Returns:
            An instance of the same operator class.
        """
        return recompile(self, updates)


@dataclass(frozen=True)
class CompilationBudget:
    """Bounds on the local data constructed for an SU(2) operator.

    All four limits are positive integer counts. Each backend checks the
    structures it needs. Exceeding a limit raises a memory error so the
    caller can revise the budget or choose another backend. Every allowed
    channel is retained in a successful construction.

    Args:
        max_sectors: Maximum number of local spin assignments in a table.
        max_sector_dimension: Maximum local intertwiner multiplicity or
            padded sector width checked during construction.
        max_table_entries: Maximum number of scalar entries in an individual
            table, block array or sector stencil checked by the compiler.
        max_connections: Maximum padded row width. The Euclidean constraint
            also uses this limit when enumerating its minimal loops.
    """

    max_sectors: int = 100_000
    max_sector_dimension: int = 2048
    max_table_entries: int = 20_000_000
    max_connections: int = 1_000_000

    def __post_init__(self):
        for value in (
            self.max_sectors,
            self.max_sector_dimension,
            self.max_table_entries,
            self.max_connections,
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise NeuralqxValueError(
                    "Compilation budgets must be positive integers."
                )

    def check(self, name, value, limit):
        """Raise a memory error when a proposed count exceeds its bound.

        Args:
            name: Description of the resource, used in the error message.
            value: Number of entries or connections required.
            limit: Inclusive maximum for that resource.
        """
        if value > limit:
            raise NeuralqxMemoryError(
                f"SU(2) {name} requires {value:,}, exceeding the configured budget {limit:,}. No sectors or channels were discarded."
            )


def require_su2(hilbert):
    if not isinstance(hilbert, SU2GaugeInvariantHilbert):
        raise NeuralqxTypeError("This operator requires SU2GaugeInvariantHilbert.")
    if any(
        len(set(edges)) != len(edges)
        for edges in hilbert.metadata.incident_edges_by_vertex
    ):
        raise NeuralqxValueError(
            "Self-loop half-edge tangents are not represented by this graph API."
        )
    return hilbert


def prefer_sector_backend(hilbert, budget, vertices=None):
    """Keep eager reference tables only when their estimated local size is small.

    The decision depends on tensor size, not a particular graph or cutoff.
    Explicit backend selection remains available for reproducibility.
    """
    from ._runtime_recoupling import path_shape

    cutoff = hilbert.two_j_max
    vertices = range(hilbert.n_vertices) if vertices is None else vertices
    for vertex in vertices:
        degree = len(hilbert.metadata.incident_edges_by_vertex[vertex])
        sectors = (cutoff + 1) ** degree
        cap = int(np.prod(path_shape(cutoff, degree, 0), dtype=object))
        # A table stores four incoming/outgoing spin shifts and a square
        # channel block per sector. Estimate that cost before enumerating it.
        if sectors > budget.max_sectors or 4 * sectors * cap * cap > min(
            4096, budget.max_table_entries
        ):
            return True
    return False


def vertex_data(hilbert, vertex):
    require_su2(hilbert)
    pos = hilbert.layout.vertex_position(vertex)
    edges = hilbert.metadata.incident_edges_by_vertex[pos]
    tokens = tuple(hilbert.graph.edges[e] for e in edges)
    vertex_id = hilbert.layout.vertex_ids[pos]
    triples = tuple(
        (
            i,
            j,
            k,
            orientation_sign(
                hilbert.graph, vertex_id, (tokens[i], tokens[j], tokens[k])
            ),
        )
        for i, j, k in combinations(range(len(edges)), 3)
    )
    return pos, edges, hilbert.layout.vertex_channel_sites[pos], triples


@lru_cache(maxsize=32)
def sector_layout(cutoff, degree, budget):
    count = (cutoff + 1) ** degree
    budget.check("local spin sectors", count, budget.max_sectors)
    if count > np.iinfo(np.int32).max:
        raise NeuralqxOverflowError("The local sector index does not fit int32.")
    sectors = tuple(product(range(cutoff + 1), repeat=degree))
    n_channels = max(degree - 3, 0)
    bases = []
    capacity = 1
    for spins in sectors:
        basis = paths(spins)
        capacity = max(capacity, len(basis))
        budget.check("intertwiner multiplicity", capacity, budget.max_sector_dimension)
        budget.check(
            "channel table entries",
            count * capacity * max(1, n_channels),
            budget.max_table_entries,
        )
        bases.append(basis)
    bases = tuple(bases)
    channels = np.zeros((count, capacity, n_channels), dtype=np.int32)
    valid = np.zeros((count, capacity), dtype=bool)
    for i, base in enumerate(bases):
        for j, path in enumerate(base):
            channels[i, j] = stored_channels(path)
            valid[i, j] = True
    channels.flags.writeable = valid.flags.writeable = False
    return sectors, bases, channels, valid


def sector_number(spins, cutoff):
    value = 0
    for spin in spins:
        value = value * (cutoff + 1) + spin
    return value


def locate(state, edge_sites, channel_sites, cutoff, channels, valid):
    spins = state[jnp.asarray(edge_sites, dtype=jnp.int32)]
    sector = jnp.dot(
        spins,
        jnp.asarray(
            [(cutoff + 1) ** i for i in range(len(edge_sites) - 1, -1, -1)],
            dtype=jnp.int32,
        ),
    )
    # With no stored channels, the validity mask alone identifies the row.
    # Avoid passing zero-width channel tables into a sharded comparison.
    matches = valid[sector]
    if channels.shape[-1]:
        local = state[jnp.asarray(channel_sites, dtype=jnp.int32)]
        matches = matches & jnp.all(channels[sector] == local[None, :], axis=-1)
    return sector, jnp.argmax(matches), jnp.any(matches)


def real_positive(value, name, *, allow_zero=False):
    if (
        isinstance(value, (bool, complex))
        or not np.isfinite(value)
        or (value < 0 if allow_zero else value <= 0)
    ):
        raise NeuralqxValueError(
            f"{name} must be finite and {'nonnegative' if allow_zero else 'positive'}."
        )
    return float(value)
