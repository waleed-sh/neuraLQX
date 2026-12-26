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


"""Column covers and selection rules for low-valence angular momenta."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
from neuralqx.operator.prebuilt.su2 import CompilationBudget
from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2._holonomy.cycles import minimal_vertex_loops
from neuralqx.operator.prebuilt.su2._output_support import SectorOutputSupport
from neuralqx.operator.prebuilt.su2._recoupling import cg
from neuralqx.operator.prebuilt.su2._recoupling import paths
from neuralqx.operator.prebuilt.su2._recoupling import six_j
from neuralqx.operator.prebuilt.su2._runtime_recoupling.basis import path_basis
from neuralqx.operator.prebuilt.su2._tables import locate
from neuralqx.operator.prebuilt.su2._tables import sector_layout

from .reference import triangle_graph


@pytest.mark.parametrize("cutoff", [1, 3])
@pytest.mark.parametrize(
    "copies,probes", [(1, None), (1, 3), (1, 8), (2, None), (2, 3)]
)
def test_residual_proposal_weights_count_distinct_fusion_outcomes(
    cutoff, copies, probes
):
    h = SU2Hilbert(triangle_graph(), two_j_max=cutoff, exact=True)
    loop = HolonomyOperator(h, (0, 1, 2), backend="sector")
    cover = SectorOutputSupport.from_kernels((loop._kernel,) * copies)
    states = jnp.asarray(h.all_states())
    keys = jax.random.split(jax.random.PRNGKey(724), len(states))
    labels, weights = jax.jit(lambda x, k: cover.draw(x, k, probes))(states, keys)
    assert cover.workspace_width(probes) > 0
    assert cover.workspace_width(None) == cover.capacity
    for source, outs, logs in zip(
        np.asarray(states), np.asarray(labels), np.asarray(weights), strict=True
    ):
        expected = {j for j in (source[0] - 1, source[0] + 1) if 0 <= j <= cutoff}
        valid = np.isfinite(logs)
        assert np.all(np.asarray(h.is_valid(outs)))
        actual = outs[valid, 0].tolist()
        if probes is None:
            assert sorted(actual) == sorted(expected)
            np.testing.assert_array_equal(logs[valid], 0)
        else:
            assert len(actual) == probes and set(actual) <= expected
            np.testing.assert_allclose(
                np.exp(logs[valid]), len(expected) / probes, rtol=3e-7
            )


def test_non_simple_and_unaddressable_support_fall_back_without_allocating():
    h = SU2Hilbert(triangle_graph(), two_j_max=1)
    kernel = HolonomyOperator(h, (0, 1, 2), backend="sector")._kernel
    fields = {
        name: getattr(kernel, name)
        for name in (
            "edges",
            "vertex_edges",
            "channel_sites",
            "incoming",
            "outgoing",
            "special",
            "cutoff",
            "capacity",
            "channel_moves",
        )
    }
    for update in ({"edges": (0, 0, 2)}, {"capacity": 2**31}):
        assert (
            SectorOutputSupport.from_kernels((SimpleNamespace(**{**fields, **update}),))
            is None
        )


@pytest.mark.parametrize(
    "spins,total",
    [((), 0), ((), 1), ((2,), 2), ((2,), 1), ((1, 2), 1), ((1, 2), 2), ((1, 2), 3)],
)
def test_zero_one_and_two_leg_fusion_sectors_obey_the_triangle_rule(spins, total):
    basis, valid = path_basis(jnp.asarray(spins, jnp.int32), 2, total)
    if len(spins) == 0:
        expected = [()] if total == 0 else []
    elif len(spins) == 1:
        expected = [spins] if total == spins[0] else []
    else:
        a, b = spins
        expected = [(a, total)] if total in range(abs(a - b), a + b + 1, 2) else []
    assert list(map(tuple, np.asarray(basis)[np.asarray(valid)])) == expected
    assert list(paths(spins, total)) == expected


@pytest.mark.parametrize(
    "labels", [(1, 1, 1, 1, 0, 0), (1, 1, 2, 2, 1, 1), (2, 0, 2, 0, 6, 0)]
)
def test_forbidden_clebsch_gordan_amplitudes_vanish_exactly(labels):
    assert cg(*labels) == 0


@pytest.mark.parametrize("labels", [(0, 0, 2, 2, 2, 2), (1, 1, 1, 1, 1, 1)])
def test_racah_symbol_vanishes_for_an_inadmissible_triangle(labels):
    assert six_j(*labels) == 0


@pytest.mark.parametrize(
    "key",
    ["max_sectors", "max_sector_dimension", "max_table_entries", "max_connections"],
)
@pytest.mark.parametrize("value", [0, True, 0.5])
def test_local_compilation_budgets_are_positive_integer_counts(key, value):
    with pytest.raises(ValueError):
        CompilationBudget(**{key: value})


def test_open_and_closed_operators_require_the_corresponding_gauge_space():
    a, b = (0, 0, 0), (1, 0, 0)
    g = Graph([(a, a), (a, b)], is_planar=True)
    h = SU2Hilbert(g, two_j_max=1)
    magnetic = SU2PeterWeylHilbert(g, two_j_max=1)
    with pytest.raises(TypeError):
        HolonomyOperator(magnetic, ())
    with pytest.raises(ValueError, match="Self-loop"):
        HolonomyOperator(h, ())
    with pytest.raises(ValueError, match=r"[Ss]elf-loop"):
        EdgeHolonomyOperator(magnetic, g.edges[0]).gauge_projection(h)


def test_tree_vertex_regulator_excludes_bridges():
    center = (0, 0, 0)
    nodes = [(1, 0, 0), (0, 1, 0), (0, 0, 1)]
    graph = Graph([(center, v) for v in nodes], is_planar=False)
    vertex = next(v for v in graph.vertices if len(graph.edges_at(v)) == 3)
    assert minimal_vertex_loops(SU2Hilbert(graph, two_j_max=1), vertex) == ()


@pytest.mark.parametrize("degree", [2, 3])
def test_vertices_without_channel_labels_still_enforce_fusion_rules(degree):
    sectors, _, channels, valid = sector_layout(1, degree, CompilationBudget())
    assert channels.shape[-1] == 0

    @jax.jit
    @jax.vmap
    def lookup(spins):
        return locate(
            spins,
            tuple(range(degree)),
            (),
            1,
            jnp.asarray(channels),
            jnp.asarray(valid),
        )

    rows, _, allowed = lookup(jnp.asarray(sectors, dtype=jnp.int32))
    np.testing.assert_array_equal(rows, np.arange(len(sectors)))
    # Two or three incident spins of 0 or 1/2 fuse to a singlet exactly
    # when the number of spin-1/2 edges is even.
    np.testing.assert_array_equal(allowed, np.sum(sectors, axis=1) % 2 == 0)


def test_sector_indices_and_recompiled_tables_are_checked_before_allocation():
    with pytest.raises(OverflowError, match="int32"):
        sector_layout(1, 31, CompilationBudget(max_sectors=2**31))
    h = SU2Hilbert(triangle_graph(), two_j_max=1, exact=True)
    loop = HolonomyOperator(h, (0, 1, 2))
    with pytest.raises(TypeError, match="constructor"):
        loop.replace(_kernel=None)
    identity = loop.replace(loop=())
    np.testing.assert_array_equal(identity.to_dense(), 2 * np.eye(2))
