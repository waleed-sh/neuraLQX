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


"""Preserve orientation and keyed-edge identity across the supported graph encodings."""

from itertools import permutations
from types import SimpleNamespace

import pytest

from neuralqx.graph import Graph
from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt import bojowald_swiderski as bs
from neuralqx.operator.prebuilt import qr
from neuralqx.operator.prebuilt import wcl
from neuralqx.operator.prebuilt.utils import graph as geometry
from neuralqx.operator.prebuilt.utils import loops
from neuralqx.utils.typing.graph import Loop

from ..reference import levels
from .reference import star


@pytest.mark.parametrize("encoding", ["edges", "tuples", "serialized", "no-sign"])
def test_old_and_current_orientation_tables_select_the_same_signed_triples(encoding):
    g = star()
    v = next(v for v in g.vertices if len(g.edges_at(v)) == 3)
    triple = tuple(g.edges_at(v))
    raw = tuple(e.as_tuple() for e in triple)
    keys = {"edges": triple, "tuples": raw, "serialized": str(raw), "no-sign": None}
    table = {} if encoding == "no-sign" else {keys[encoding]: -1}
    metadata = SimpleNamespace(signs={v: table}, edges_at=g.edges_at)
    assert geometry.orientation_sign(metadata, v, triple) == (0 if not table else -1)
    assert geometry.orientation_sign(metadata, v, triple[::-1]) == 0
    incident = geometry.incident_edge_tuples(metadata, v, 3)
    assert set(incident) == (
        {triple} if encoding == "edges" else set(permutations(triple))
    )


def test_radial_and_graph_vertex_identifiers_are_unambiguous():
    h = HalfLadderGraph(4)
    for i, v in enumerate(h.vertices_k):
        assert geometry.k_vertex(h, i) == geometry.k_vertex(h, v) == (v, i)
    vertices = tuple(h.vertices)
    assert geometry.graph_vertex(h, 0) == vertices[0]
    for v in (vertices[0], vertices[-1]):
        assert geometry.graph_vertex(h, v) == v
    for v in [False, -1, len(h.vertices_k), (77, 9, 3)]:
        with pytest.raises((TypeError, ValueError)):
            geometry.k_vertex(h, v)
    with pytest.raises(TypeError):
        geometry.graph_vertex(h, False)
    edge = h.edges[0]
    assert geometry.edge_emanates_from(edge, edge.start)
    assert not geometry.edge_emanates_from(edge, edge.end)
    assert geometry.other_endpoint(edge, edge.end) == edge.start
    outside = next(v for v in h.vertices if v not in edge.vertices)
    for func in (geometry.other_endpoint, geometry.edge_emanates_from):
        with pytest.raises(ValueError):
            func(edge, outside)


@pytest.mark.parametrize(
    "token,expected",
    [
        (" Raising ", 1),
        ("down", -1),
        ("-", -1),
        (2, 1),
        (-7, -1),
        (0, -1),
        ("legacy-default", 1),
    ],
)
def test_dressed_loop_serialization_retains_signed_multiplicity(token, expected):
    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    h = U1Hilbert(Graph([(a, b), (b, c), (c, a)]), cutoff=1)
    edges = h.graph.edges
    wanted = tuple(h.graph.edge_to_index(e) for e in edges)
    for record in [
        tuple((e, {"type": token}) for e in edges),
        SimpleNamespace(dressed_edges=[(e, token) for e in edges]),
    ]:
        assert loops.parse_loop(h, record) == (wanted, (expected,) * len(edges))
    assert loops.parse_loop(h, Loop(edges)) == (wanted, (1, 1, 1))
    assert loops.parse_loop(h, edges) == (wanted, (1, 1, 1))
    assert loops.parse_loop(h, SimpleNamespace(dressed_edges=None)) == ((), ())


@pytest.mark.parametrize(
    "kind",
    [
        "wrong-space",
        "planar",
        "nonplanar",
        "not-radial",
        "few-links",
        "ambiguous-site",
        "bad-site",
        "ambiguous-copy",
        "bad-copy",
        "zero-immirzi",
        "radial-endpoint",
    ],
)
def test_domain_errors_identify_incompatible_physical_inputs(kind):
    planar = U1Hilbert(star(True), cutoff=1, gauge_dimensions=3)
    spatial = U1Hilbert(star(False), cutoff=1, gauge_dimensions=3)
    qrspace = U1Hilbert(star(), cutoff=1, positive_qn=True)
    short = U1Hilbert(Graph([((0, 0, 0), (1, 0, 0))]), cutoff=1, positive_qn=True)
    radial = U1Hilbert(HalfLadderGraph(3), cutoff=1)
    calls = {
        "wrong-space": lambda: wcl.NumberOperator(levels(), 0),
        "planar": lambda: wcl.PlanarVolumeOperator(spatial, 0),
        "nonplanar": lambda: wcl.VolumeOperator(planar, 0),
        "not-radial": lambda: bs.SphericalVolumeOperator(qrspace, 0),
        "few-links": lambda: qr.QREuclideanConstraintOperator(short),
        "ambiguous-site": lambda: qr.QRFluxOperator(qrspace, True),
        "bad-site": lambda: qr.QRFluxOperator(qrspace, 3),
        "ambiguous-copy": lambda: wcl.NumberOperator(spatial, 0, copy=False),
        "bad-copy": lambda: wcl.NumberOperator(spatial, 0, copy=3),
        "zero-immirzi": lambda: qr.QRLorentzianConstraintOperator(qrspace, immirzi=0),
        "radial-endpoint": lambda: bs.BojowaldSwiderskiVertexConstraintOperator(
            radial, 0
        ),
    }
    with pytest.raises((ValueError, TypeError, IndexError)):
        calls[kind]()
