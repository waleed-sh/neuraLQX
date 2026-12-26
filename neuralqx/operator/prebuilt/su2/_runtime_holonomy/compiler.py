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


"""Prepare static loop shifts, channel moves and resource bounds for the sector backend."""

from itertools import product

import jax.numpy as jnp
import numpy as np
from scipy.special import gammaln

from .._runtime_recoupling.basis import path_shape
from .._tables import vertex_data
from .kernel import SectorLoopKernel


def compile_sector_loop(
    hilbert,
    edges,
    directions,
    vertices,
    budget,
    *,
    special_vertex=None,
    adjoint=False,
    volume=None,
):
    """Compile the loop geometry and channel choices for sampled-sector rows."""
    local_edges, sites, inc, out, moves, caps = [], [], [], [], [], []
    special = vertices.index(special_vertex) if special_vertex is not None else -1
    cutoff = hilbert.two_j_max
    triples = ()
    max_degree = 0
    for pos, v in enumerate(vertices):
        _, local, channels, orientations = vertex_data(
            hilbert, hilbert.layout.vertex_ids[v]
        )
        i, o = local.index(edges[pos - 1]), local.index(edges[pos])
        degree = len(local)
        max_degree = max(max_degree, degree)
        local_edges.append(local)
        sites.append(channels)
        inc.append(i)
        out.append(o)
        if pos == special:
            triples = orientations
            # The external channel space is invariant. A fundamental insertion
            # gives the intermediate state total spin 1/2 and allows one more
            # unit of doubled edge spin than the external cutoff.
            cap = int(np.prod(path_shape(cutoff, degree, 0), dtype=object))
            intermediate = int(np.prod(path_shape(cutoff + 1, degree, 1), dtype=object))
            budget.check(
                "covariant sector padding", intermediate, budget.max_sector_dimension
            )
            budget.check(
                "covariant density stencil entries",
                intermediate * 3 ** max(degree - 2, 0),
                budget.max_table_entries,
            )
            caps.append(cap)
            moves.append(jnp.empty((0, len(channels)), dtype=jnp.int32))
        else:
            # In a left-associated coupling tree the two inserted spinors
            # change only channels between the incoming and outgoing legs.
            active = [k for k in range(len(channels)) if min(i, o) <= k + 1 < max(i, o)]
            count = 2 ** len(active)
            budget.check(
                "ordinary vertex channel choices", count, budget.max_connections
            )
            budget.check(
                "ordinary vertex channel-move entries",
                count * max(1, len(channels)),
                budget.max_table_entries,
            )
            changes = np.zeros((count, len(channels)), dtype=np.int32)
            if active:
                changes[:, active] = np.asarray(
                    tuple(product((-1, 1), repeat=len(active)))
                )
            moves.append(jnp.asarray(changes))
            caps.append(len(changes))
    count = 2 ** len(edges) * int(np.prod(caps, dtype=object))
    budget.check("padded loop connections", count, budget.max_connections)
    choice = np.asarray(tuple(product(*(range(c) for c in caps))), dtype=np.int32)
    shifts = np.asarray(tuple(product((-1, 1), repeat=len(edges))), dtype=np.int32)
    logs = gammaln(np.arange(4 * max_degree * (cutoff + 2) + 32) + 1.0)
    return SectorLoopKernel(
        edges,
        tuple(local_edges),
        tuple(sites),
        tuple(inc),
        tuple(out),
        cutoff,
        (-1) ** directions.count(-1),
        special,
        triples,
        volume,
        adjoint,
        tuple(moves),
        jnp.asarray(logs),
        jnp.asarray(np.tile(choice, (len(shifts), 1))),
        jnp.asarray(np.repeat(shifts, len(choice), axis=0)),
    )
