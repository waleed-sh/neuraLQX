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


"""Directed loops retain traversal order, edge multiplicities and independent dressing."""

import pytest

from neuralqx.utils.typing.graph import Edge
from neuralqx.utils.typing.graph import Loop
from neuralqx.utils.typing.graph import Vertex


def test_directed_parallel_edges_and_closed_walk_keep_all_visits():
    a, b = Vertex(0, 0, 0), Vertex(1, -2, 0.5)
    edges = [Edge(a, b, 1), Edge(b, a, 2), Edge(a, a, 3)]
    loop = Loop.from_like(e.as_tuple() for e in edges)
    assert (
        loop.is_closed
        and loop.vertices == (a, b, a, a)
        and loop.unique_vertices == (a, b)
    )
    assert loop.length == loop.n_edges == len(loop) == 3 and loop.keys == (1, 2, 3)
    assert (
        tuple(loop) == loop.edges == loop.as_tuple() == tuple(edges)
        and loop.as_list() == edges
    )
    assert loop[0] == edges[0] and tuple(loop[1:]) == tuple(edges[1:])
    assert Loop.from_like(loop) is loop
    for v in (a, b):
        assert len(v) == 3 and tuple(v) == v.as_tuple() and v[-1] == v.z
        assert str(v) == repr(v)
    assert Edge.from_like(edges[0]) is edges[0]
    assert Edge.from_like(edges[0], key=4) == Edge(a, b, 4)
    for e in edges:
        assert (
            len(e) == 3
            and tuple(e) == e.as_tuple()
            and e[2] == e.key
            and e.vertices == (e.start, e.end)
        )
        assert str(e) == repr(e)


def test_dressed_loop_copies_metadata_at_input_output_and_copy_boundaries():
    a, b = (0, 0, 0), (1, 0, 0)
    edges = [(a, b, 4), (b, a, 1)]
    tags = [dict(type="creation", key=4), dict(type="annihilation", key=1)]
    plain = Loop(edges)
    marked = plain.with_dressing(tags)
    tags[0]["key"] = 77
    assert (
        marked.dressing[0]["key"] == 4
        and plain.dressing is None
        and plain.dressed_edges is None
    )
    cloned = Loop.from_dressed(marked.dressed_edges)
    assert cloned.dressed_edges == marked.copy().dressed_edges
    cloned.dressing[0]["key"] = 99
    assert cloned.dressing == marked.dressing
    assert "Loop" in repr(marked)
    assert marked.without_dressing().dressing is None
    marked.dressing = None
    assert cloned.dressing is not None and marked.dressing is None


@pytest.mark.parametrize(
    "tags,error",
    [
        ([], ValueError),
        ([{}], ValueError),
        ([dict(type="creation", key=-1)], ValueError),
        ([dict(type="creation", key=True)], TypeError),
        ([1], TypeError),
    ],
)
def test_invalid_edge_dressing_preserves_original(tags, error):
    a = (0, 0, 0)
    loop = Loop([(a, a, 2)], dressing=[dict(type="annihilation", key=2)])
    before = loop.dressing
    with pytest.raises(error):
        loop.dressing = tags
    assert loop.dressing == before


@pytest.mark.parametrize(
    "make",
    [
        lambda: Loop([]),
        lambda: Loop([((0, 0, 0), (1, 0, 0))]),
        lambda: Loop([((0, 0, 0), (1, 0, 0)), ((2, 0, 0), (0, 0, 0))]),
        lambda: Loop.from_like("abc"),
        lambda: Loop.from_dressed([1]),
        lambda: Edge.from_like("no"),
        lambda: Edge((0, 0, 0), (0, 0, 0), -1),
        lambda: Edge((0, 0, 0), (0, 0, 0), True),
        lambda: Vertex.from_like("xyz"),
    ],
)
def test_invalid_graph_objects_fail_at_construction(make):
    with pytest.raises((TypeError, ValueError)):
        make()


def test_dressed_input_must_identify_the_correct_parallel_edge():
    a, b = (0, 0, 0), (1, 0, 0)
    loop = Loop([(a, b, 1), (b, a, 2)])
    labels = [
        ((a, b, 1), {"type": "creation", "key": 1}),
        ((b, a, 2), {"type": "annihilation", "key": 2}),
    ]
    loop.dressing = labels
    assert loop.dressed_edges[0] == (Edge(a, b, 1), labels[0][1])
    for change in ([labels[1], labels[0]], [dict(type="creation", key=9), labels[1]]):
        with pytest.raises(ValueError, match=r"key|edge"):
            loop.dressing = change
    assert loop.dressed_edges[1] == (Edge(b, a, 2), labels[1][1])
