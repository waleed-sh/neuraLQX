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


"""Partitioned physical bases, mixed-radix labels, and oriented flux projection."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.graph import Graph
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import SU2PeterWeylHilbert
from neuralqx.hilbert import U1GaugeInvariantHilbert
from tests.samplers.reference import path_graph
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("kind", ["homogeneous", "heterogeneous", "peter-weyl"])
@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("reverse", [False, True])
def test_sharded_basis_numbers_and_membership_follow_global_row_order(
    kind, axis, reverse
):
    mesh = work_mesh(reverse)
    if kind == "peter-weyl":
        space = SU2PeterWeylHilbert(path_graph(1), two_j_max=2)
        triples = np.array(
            [
                (j, m, n)
                for j in range(3)
                for m in range(-j, j + 1, 2)
                for n in range(-j, j + 1, 2)
            ]
        )
        basis = np.arange(len(triples))[:, None]
    elif kind == "heterogeneous":
        domains = ((5, -1), (6,), (3, 1, -7))
        space = HeterogeneousHilbert(
            path_graph(3), HeterogeneousLocalSpace(edge_spaces=dict(enumerate(domains)))
        )
        basis = np.array(list(product(*domains)))
    else:
        domains = ((2, -1),) * 3
        space = HomogeneousHilbert(path_graph(3), domains[0])
        basis = np.array(list(product(*domains)))
    assert space.dimension == len(basis)
    n = jax.device_count()
    shape = (n, len(basis)) if axis == 0 else (len(basis), n)
    ids = np.random.default_rng(108).permutation(n * len(basis)).reshape(shape) % len(
        basis
    )
    axes = ("chains", None) if axis == 0 else (None, "chains")
    labels = place(ids.astype(np.int32), mesh, *axes)
    out = NamedSharding(mesh, P(*axes, None))
    states = jax.jit(space.numbers_to_states, out_shardings=out)(labels)
    check_slices(states, basis[ids], partitions=n)
    if kind == "peter-weyl":
        decoded = jax.jit(
            lambda x: jnp.stack(space.decode(x), axis=-1), out_shardings=out
        )(labels)
        check_slices(decoded, triples[ids], partitions=n)
        check_slices(
            jax.jit(
                lambda t: space.encode(t[..., 0], t[..., 1], t[..., 2]),
                out_shardings=labels.sharding,
            )(decoded),
            ids,
            partitions=n,
        )
    rank = jax.jit(space.states_to_numbers, out_shardings=labels.sharding)(states)
    check_slices(rank, ids, partitions=n)
    bad = basis[ids].copy()
    mask = (np.arange(ids.size).reshape(shape) % 3) != 0
    bad[~mask, 0] = 100
    actual = jax.jit(space.is_valid, out_shardings=labels.sharding)(
        place(bad.astype(np.int32), mesh, *axes, None)
    )
    check_slices(actual, mask, partitions=n)


@pytest.mark.parametrize("copies", [1, 2, 3])
@pytest.mark.parametrize("cutoff", [1, 2])
@pytest.mark.parametrize("reverse", [False, True])
def test_projection_preserves_every_free_flux_and_cancels_oriented_charge(
    copies, cutoff, reverse
):
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    # A self-loop carries free flux and the pendant bridge must carry zero.
    graph = Graph([(a, b), (c, b), (c, a), (a, a), (b, (3, 0, 0))], is_planar=True)
    space = U1GaugeInvariantHilbert(
        graph, cutoff=cutoff, gauge_dimensions=copies, auto_constraint=True
    )
    basis = np.array(list(product(range(-cutoff, cutoff + 1), repeat=2)))
    expected = np.column_stack(
        (basis[:, 0], -basis[:, 0], basis[:, 0], basis[:, 1], np.zeros(len(basis), int))
    )
    rows = np.random.default_rng(42).integers(
        -cutoff, cutoff + 1, (jax.device_count() * 15, copies, 5), dtype=np.int32
    )
    lookup = {tuple(row[list(space.topology.free)]): row for row in expected}
    reference = np.array(
        [[lookup[tuple(g[list(space.topology.free)])] for g in row] for row in rows]
    )
    mesh = work_mesh(reverse)
    source = place(rows.reshape(len(rows), -1), mesh, "chains", None)
    output = jax.jit(space.reimpose_gauge_fixing, out_shardings=source.sharding)(source)
    check_slices(
        output, reference.reshape(len(rows), -1), partitions=jax.device_count()
    )
    check_slices(
        jax.jit(space.reimpose_gauge_fixing, out_shardings=source.sharding)(output),
        reference.reshape(len(rows), -1),
        partitions=jax.device_count(),
    )
    mask = jax.jit(space.is_valid, out_shardings=NamedSharding(mesh, P("chains")))(
        source
    )
    check_slices(
        mask, np.all(rows == reference, axis=(1, 2)), partitions=jax.device_count()
    )
