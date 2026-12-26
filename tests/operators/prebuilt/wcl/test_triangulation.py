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


"""Vertex constraint order, oriented tetrahedra and ket amplitudes."""

from collections import defaultdict
from itertools import combinations
from itertools import permutations
from math import comb

import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.hilbert.u1 import U1Hilbert
from neuralqx.lqx import LqxWCL3D
from neuralqx.lqx import LqxWCL4D
from neuralqx.operator import Squared
from neuralqx.operator.prebuilt import wcl

from ...precision import assert_close


def graph_with_loops(planar):
    v, a, b, c, d = (0, 0, 0), (1, 0, 0), (0, 1, 0), (-1, 0, 0), (0, -1, 0)
    if planar:
        return Graph([(v, a), (a, b), (b, v), (v, c), (c, d), (d, v)], is_planar=True)
    vertices = [v, a, b, (0, 0, 1)]
    # The mixed stored directions exercise incoming segments and both loop ends.
    return Graph(
        [
            (x, y) if i % 2 else (y, x)
            for i, (x, y) in enumerate(combinations(vertices, 2))
        ],
        is_planar=False,
    )


def volume(hilbert, vertex, state, planar):
    """Scalar volume definition, independent of the compiled operator helpers."""
    charges = np.asarray(state).reshape(3, hilbert.tiny_size).T
    raw = np.zeros(3) if planar else 0.0
    for edges in permutations(hilbert.graph.edges_at(vertex), 2 if planar else 3):
        q = [charges[hilbert.graph.edge_to_index(e)] for e in edges]
        product = np.cross(q[0], q[1]) if planar else np.dot(q[0], np.cross(q[1], q[2]))
        raw = raw + hilbert.graph.signs[vertex][edges] * product
    return np.sqrt(np.linalg.norm(raw)) if planar else np.sqrt(abs(raw))


def shift(hilbert, state, sites, steps):
    result = np.array(state, copy=True)
    for site, step in zip(sites, steps, strict=True):
        result[site] = (
            hilbert.q_min
            + ((result[site] - hilbert.q_min) / hilbert.q_step + step)
            % hilbert.local_size
            * hilbert.q_step
        )
    return result


@pytest.mark.parametrize("planar", [True, False])
def test_forward_rows_represent_the_defined_ket_constraint(planar):
    graph = graph_with_loops(planar)
    hilbert = U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    cls = (
        wcl.Thiemann2p1VertexConstraintOperator
        if planar
        else wcl.Thiemann3p1VertexConstraintOperator
    )
    rng = np.random.default_rng(62)
    vertices = (
        [max(graph.vertices, key=lambda v: len(graph.edges_at(v)))]
        if planar
        else graph.vertices
    )
    found_nonzero = False
    for vertex in vertices:
        operator = cls(hilbert, vertex, lapse=1.7)
        for state in rng.integers(-2, 3, (3, hilbert.size)):
            # Build columns from H|q>, then read those entries from the returned rows.
            column = defaultdict(float)
            for term in operator._terms:
                for copy in range(3):
                    v0 = volume(hilbert, vertex, state, planar)
                    if planar:
                        differences = [
                            v0
                            - volume(
                                hilbert,
                                vertex,
                                shift(hilbert, state, (site,), (step,)),
                                True,
                            )
                            for site, step in (
                                (term.seg_k_sites[copy], term.seg_k_shift),
                                (term.seg_l_sites[copy], term.seg_l_shift),
                            )
                        ]
                        coefficient = term.weight * np.prod(differences)
                        branches = [(1, 1)]
                    else:
                        site = term.segment_sites[copy]
                        edge = graph.index_to_edge(site % hilbert.tiny_size)
                        # Derive the inverse outward shift from geometry, not stored metadata.
                        inverse_outward = -1 if edge.start == vertex else 1
                        coefficient = term.coefficient * (
                            v0
                            - volume(
                                hilbert,
                                vertex,
                                shift(hilbert, state, (site,), (inverse_outward,)),
                                False,
                            )
                        )
                        branches = [(1, 1), (-1, -1)]
                    for direction, sign in branches:
                        target = shift(
                            hilbert,
                            state,
                            term.loop_sites_by_copy[copy],
                            tuple(direction * x for x in term.loop_directions),
                        )
                        column[tuple(target)] += 1.7 * sign * coefficient
            targets = np.asarray(list(column))
            back, mels = operator.get_conn_padded(targets, use_streaming=False)
            actual = np.sum(
                np.where(np.all(np.asarray(back) == state, axis=-1), mels, 0), axis=-1
            )
            assert_close(actual, list(column.values()), atol=1e-11, rtol=1e-11)
            adjoint_targets, adjoint_mels = operator.adjoint.get_conn_padded(
                state, use_streaming=False
            )
            adjoint_row = defaultdict(float)
            for target, mel in zip(
                np.asarray(adjoint_targets), np.asarray(adjoint_mels), strict=True
            ):
                adjoint_row[tuple(target)] += mel
            assert adjoint_row.keys() == column.keys()
            assert_close(
                [adjoint_row[target] for target in column],
                np.conjugate(list(column.values())),
                atol=1e-11,
                rtol=1e-11,
            )
            found_nonzero |= np.any(abs(actual) > 1e-8)
    assert found_nonzero


def test_three_plus_one_triplets_signs_and_normalization_at_valence_four():
    vertices = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)]
    graph = Graph(
        [
            (b, a) if i % 2 else (a, b)
            for i, (a, b) in enumerate(combinations(vertices, 2))
        ],
        is_planar=False,
    )
    hilbert = U1Hilbert(graph, cutoff=2, gauge_dimensions=3)
    for vertex in graph.vertices:
        incident = [e for e in graph.edges if vertex in e.vertices]
        operator = wcl.Thiemann3p1VertexConstraintOperator(hilbert, vertex)
        expected = {}
        # An independent subset construction fixes all three choices of segment.
        for a, b, c in combinations(incident, 3):
            for first, second, segment, parity in (
                (a, b, c, 1),
                (a, c, b, -1),
                (b, c, a, 1),
            ):
                di, dj, dk = [
                    1 if e.start == vertex else -1 for e in (first, second, segment)
                ]
                key = (
                    frozenset(
                        (graph.edge_to_index(first), graph.edge_to_index(second))
                    ),
                    graph.edge_to_index(segment),
                )
                expected[key] = (
                    -parity * di * dj * dk / (2 * comb(4, 3)),
                    -dk,
                    first,
                    second,
                )
        assert len(operator._terms) == 3 * comb(4, 3)
        seen = set()
        for term in operator._terms:
            sites = term.loop_sites_by_copy[0]
            pair = frozenset(
                site for site in sites if vertex in graph.index_to_edge(site).vertices
            )
            key = pair, term.segment_sites[0]
            coefficient, segment_shift, first, second = expected[key]
            assert key not in seen
            seen.add(key)
            assert term.coefficient == coefficient
            assert term.segment_shift == segment_shift
            directions = dict(zip(sites, term.loop_directions, strict=True))
            assert directions[graph.edge_to_index(first)] == (
                1 if first.start == vertex else -1
            )
            assert directions[graph.edge_to_index(second)] == (
                -1 if second.start == vertex else 1
            )
        assert seen == set(expected)


@pytest.mark.parametrize("model_type,planar", [(LqxWCL3D, True), (LqxWCL4D, False)])
def test_quadratic_thiemann_factories_default_to_h_hdagger(model_type, planar):
    hilbert = U1Hilbert(graph_with_loops(planar), cutoff=2, gauge_dimensions=3)
    model = model_type(hilbert)
    for alternative in (False, True):
        constraints = model.thiemann_quadratic_constraint(alternative=alternative)
        assert constraints
        assert all(
            isinstance(q, Squared) and q.operator.adjoint_flag is (not alternative)
            for q in constraints
        )
    with pytest.raises(TypeError, match="adjoint"):
        model.thiemann_quadratic_constraint(adjoint=True)
    with pytest.raises(NotImplementedError):
        model.thiemann_quadratic_constraint(lazy=False)
