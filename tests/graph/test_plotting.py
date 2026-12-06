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


"""Check the geometric information returned by the headless plotting API."""

from io import BytesIO

import matplotlib.pyplot as plt
import numpy as np
import pytest

from neuralqx.graph import Graph
from neuralqx.graph import utils

A, B, C = (0, 0, 0), (4, 0, 0), (0, 2, 4)


@pytest.fixture(autouse=True)
def close_test_figures():
    original = set(plt.get_fignums())
    yield
    for new_figure in set(plt.get_fignums()) - original:
        plt.close(new_figure)


def assert_renders(figure):
    image = BytesIO()
    figure.savefig(image, format="png")
    assert image.getvalue().startswith(b"\x89PNG\r\n\x1a\n")


@pytest.mark.parametrize("planar", [False, True])
def test_coordinate_plot_places_dual_links_at_primal_midpoints(planar):
    graph = Graph([(A, B), (B, C), (C, A)], is_planar=planar)
    figure = plt.figure()
    axes = figure.add_subplot(projection=None if planar else "3d")
    assert graph.plot(
        ax=axes,
        show=False,
        layout="coordinates",
        include_dual=True,
        reference_mesh=False,
        depth_colorbar=False,
        title="Triangle",
    ) == (figure, axes)
    dim = 2 if planar else 3
    points = [np.array(v[:dim]) for v in (A, B, C)]
    midpoints = [
        tuple((a + b) / 2) for a, b in zip(points, points[1:] + points[:1], strict=True)
    ]
    segments = [
        line.get_data() if planar else line.get_data_3d() for line in axes.lines
    ]
    assert {frozenset(zip(*s, strict=True)) for s in segments} == {
        frozenset((a, b)) for a in midpoints for b in midpoints if a != b
    }
    assert {label.get_text() for label in axes.texts} == {"0", "1", "2"}
    assert axes.get_title() == "Triangle"
    assert_renders(figure)


@pytest.mark.parametrize("count", [1, 2, 3, 4])
def test_parallel_arrows_have_distinct_symmetric_curvature(count):
    graph = Graph([(A, B)] * count, is_planar=True)
    _, axes = utils.plot_graph(
        graph, show=False, with_labels=False, layout="coordinates"
    )
    curvatures = sorted(arrow.get_connectionstyle().rad for arrow in axes.patches)
    assert len(set(curvatures)) == count
    np.testing.assert_allclose(curvatures, -np.array(curvatures[::-1]), atol=1e-14)
    assert not axes.texts


@pytest.mark.parametrize("planar", [False, True])
def test_spring_layout_is_reproducible_and_preserves_input_geometry(planar):
    graph = Graph([(A, B), (C, B)], is_planar=planar)
    original = graph.graph_positions.copy()

    def positions(seed):
        _, axes = graph.plot(
            show=False, seed=seed, depth_colorbar=False, reference_mesh=False
        )
        return np.array(
            [
                label.get_position() if planar else label.get_position_3d()
                for label in axes.texts
            ]
        )

    first = positions(90)
    np.testing.assert_allclose(first, positions(90))
    assert not np.allclose(first, positions(4))
    np.testing.assert_allclose(first.mean(axis=0), 0, atol=1e-12)
    assert max(np.linalg.norm(first, axis=1)) == pytest.approx(1.0)
    assert graph.graph_positions == original


@pytest.mark.parametrize("planar", [False, True])
@pytest.mark.parametrize("edges", [[], [(A, A)]], ids=["empty", "single-vertex"])
def test_degenerate_graphs_render_without_nonfinite_limits(edges, planar):
    graph = Graph(edges, is_planar=planar)
    figure, axes = graph.plot(show=False, include_dual=True, with_labels=False)
    assert not axes.texts
    if not planar:
        assert len(figure.axes) == 2
        assert figure.axes[1].get_ylabel() == "Projected depth"
        assert np.isfinite(axes.get_zlim()).all()
    assert np.isfinite([axes.get_xlim(), axes.get_ylim()]).all()
    assert_renders(figure)


def test_constructor_display_is_opt_in(monkeypatch):
    shown = []
    monkeypatch.setattr(plt, "show", lambda: shown.append(plt.gcf()))
    graph = Graph([(A, B)], is_planar=True, plot=True)
    graph.plot(show=False)
    assert len(shown) == 1
    with pytest.raises(ValueError, match="layout"):
        graph.plot(show=False, layout="unknown")
