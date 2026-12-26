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


"""Check flat configurations against named edge and vertex degrees of freedom."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import GraphHilbertLayout
from neuralqx.hilbert import HeterogeneousHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert import SiteDof
from neuralqx.hilbert import VectorRange


@pytest.mark.jaxjit
def test_ragged_entity_values_and_inverse_coordinates(triangle):
    # Component-major edge sites are e0.x, e2.x, e0.y. Vertex sites follow.
    binary = LocalRange(0, 1, 2)
    vector = VectorRange(binary, 2)
    spec = HeterogeneousLocalSpace(
        edge_spaces=[(triangle.index_to_edge(0), vector), (2, binary)],
        vertex_spaces={triangle.vertices[0]: binary, 1: vector},
    )
    space = HeterogeneousHilbert(triangle, spec)
    layout = space.layout
    assert (layout.edge_widths, layout.vertex_widths) == ((2, 0, 1), (1, 2, 0))
    assert (layout.edge_offsets, layout.vertex_offsets) == ((0, -1, 1), (0, 1, -1))
    records = [
        ("edge", 0, 0),
        ("edge", 2, 0),
        ("edge", 0, 1),
        ("vertex", 0, 0),
        ("vertex", 1, 0),
        ("vertex", 1, 1),
    ]
    assert [(d.kind, d.entity_index, d.component) for d in layout.dofs] == records
    for site, (kind, entity, component) in enumerate(records):
        if kind == "edge":
            assert layout.edge_site(triangle.index_to_edge(entity), component) == site
            assert layout.site_to_edge(site) == (entity, component)
        else:
            assert layout.vertex_site(triangle.vertices[entity], component) == site
            assert layout.site_to_vertex(site) == (entity, component)
    flat = np.arange(24, dtype=np.int32).reshape(2, 2, 6)
    view = jax.jit(space.view)(flat)
    assert view.edges[1] is None and view.vertices[2] is None
    np.testing.assert_array_equal(view.edges[0], flat[..., [0, 2]])
    np.testing.assert_array_equal(view.edges[2], flat[..., 1])
    np.testing.assert_array_equal(view.vertices[0], flat[..., 3])
    np.testing.assert_array_equal(view.vertices[1], flat[..., [4, 5]])
    np.testing.assert_array_equal(jax.jit(space.flatten)(view), flat)
    np.testing.assert_array_equal(
        space.edge_values(flat, triangle.index_to_edge(0)), flat[..., [0, 2]]
    )
    np.testing.assert_array_equal(space.vertex_values(flat, 1), flat[..., [4, 5]])

    with pytest.raises(ValueError, match="heterogeneous"):
        _ = layout.edge_width
    with pytest.raises(ValueError, match="heterogeneous"):
        _ = layout.vertex_width
    for malformed in (
        [None, None, 1],
        [jnp.zeros(1), None, 1],
        [jnp.zeros(2), 0, 1],
        [0, 1],
    ):
        with pytest.raises(ValueError):
            layout.flatten(edges=malformed, vertices=view.vertices)
    with pytest.raises(ValueError):
        layout.edge_values(flat, 1)
    with pytest.raises(ValueError):
        layout.edge_site(1)
    for operation in (
        lambda: layout.vertex_site(2, 1),
        lambda: layout.vertex_site(0, 2),
        lambda: layout.edge_site(3),
        lambda: layout.vertex_site(-1),
        lambda: layout.site_to_edge(3),
        lambda: layout.site_to_vertex(1),
    ):
        with pytest.raises((IndexError, ValueError)):
            operation()
    with pytest.raises(KeyError):
        layout.vertex_site((8, 0, 0))


@pytest.mark.parametrize(
    "edges,vertices,width",
    [
        (True, True, 1),
        (True, False, 2),
        (False, True, 3),
    ],
)
def test_uniform_layout_gathers_each_component_of_each_entity(
    triangle, edges, vertices, width
):
    local = LocalRange(-2, 2, 3)
    space = HomogeneousHilbert(
        triangle,
        local if width == 1 else VectorRange(local, width),
        edges=edges,
        vertices=vertices,
    )
    assert space.local_size == 3
    assert space.layout.edge_width == (width if edges else 0)
    assert space.layout.vertex_width == (width if vertices else 0)
    raw = np.arange(space.size * 2).reshape(2, space.size)
    view = space.view(raw)
    offset = 0
    for enabled, values, n, lookup in [
        (edges, view.edges, 3, space.edge_values),
        (vertices, view.vertices, 3, space.vertex_values),
    ]:
        if enabled:
            expected = (
                raw[:, offset : offset + n * width].reshape(2, width, n).swapaxes(1, 2)
            )
            if width == 1:
                expected = expected[..., 0]
            np.testing.assert_array_equal(values, expected)
            np.testing.assert_array_equal(lookup(raw, 1), expected[:, 1])
            offset += n * width
        else:
            assert values is None
    np.testing.assert_array_equal(
        space.flatten(edges=view.edges, vertices=view.vertices), raw
    )
    with pytest.raises(ValueError):
        space.flatten()
    with pytest.raises(ValueError):
        space.view(raw[..., :-1])
    with pytest.raises(ValueError):
        space.flatten(edges=jnp.zeros(1), vertices=jnp.zeros(1))
    for fn in (
        space.states_to_local_indices,
        space.local_indices_to_states,
        space.local_states_valid,
    ):
        with pytest.raises(ValueError):
            fn(np.zeros(space.size + 1))


def test_layout_rejects_nonexistent_entities_and_empty_degrees(triangle):
    with pytest.raises(ValueError):
        GraphHilbertLayout(triangle)
    with pytest.raises(ValueError):
        GraphHilbertLayout(triangle, edge_spaces=((0, 1),))
    with pytest.raises(ValueError):
        HeterogeneousLocalSpace()
    for spec, error in [
        (HeterogeneousLocalSpace(edge_spaces={3: (0, 1)}), IndexError),
        (HeterogeneousLocalSpace(vertex_spaces={3: (0, 1)}), IndexError),
        (HeterogeneousLocalSpace(vertex_spaces={(9, 0, 0): (0, 1)}), KeyError),
    ]:
        with pytest.raises(error):
            HeterogeneousHilbert(triangle, spec)
    for args in (
        (0, "face", 0, 0),
        (-1, "edge", 0, 0),
        (0, "vertex", -1, 0),
        (0, "edge", 0, -1),
    ):
        with pytest.raises(ValueError):
            SiteDof(*args)
    with pytest.raises(TypeError):
        HomogeneousHilbert(triangle, (0, 1), edges=1)
    with pytest.raises(ValueError):
        HomogeneousHilbert(triangle, (0, 1), edges=False)
