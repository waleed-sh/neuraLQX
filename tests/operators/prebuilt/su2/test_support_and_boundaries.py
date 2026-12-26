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


"""Wilson fusion degrees, empty regulators and invalid spin input."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator
from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
from neuralqx.operator.prebuilt.su2 import VolumeOperator
from neuralqx.operator.prebuilt.su2._holonomy.cycles import minimal_vertex_loops
from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation
from neuralqx.operator.residual_proposal import DiagonalSupport

from .reference import triangle_graph


@pytest.mark.parametrize("backend", ["sector", "table"])
@pytest.mark.parametrize("cutoff,empty", [(0, False), (2, False), (2, True)])
def test_character_degree_counts_and_compact_rows_on_the_entire_basis(
    backend, cutoff, empty
):
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=cutoff, exact=True)
    loop = () if empty else (0, 1, 2)
    op = HolonomyOperator(hilbert, loop, backend=backend)
    states = jnp.asarray(hilbert.all_states())
    spins = np.asarray(states[:, 0])
    degrees = (
        np.zeros_like(spins) if empty else (spins > 0).astype(int) + (spins < cutoff)
    )
    np.testing.assert_array_equal(
        op.get_conn_offdiagonal_degrees(states[None]), degrees[None]
    )
    np.testing.assert_array_equal(
        op.get_conn_offdiagonal_degrees(states[-1]), degrees[-1]
    )
    # chi_(1/2) chi_j = chi_(j+1/2) + chi_(j-1/2), truncated at both ends.
    expected = (
        2 * np.eye(len(states)) if empty else (np.abs(spins[:, None] - spins) == 1)
    )
    compact = op.get_conn_compact(states)
    if compact is None:
        targets, weights = op.get_conn_padded(states)
        sources = np.broadcast_to(
            np.arange(len(states))[:, None], weights.shape
        ).ravel()
    else:
        targets, weights, sources = compact
    weights = np.asarray(weights).ravel()
    targets = np.asarray(targets).reshape(-1, hilbert.size)
    active = weights != 0
    lookup = {tuple(state): i for i, state in enumerate(np.asarray(states))}
    found = np.zeros(expected.shape)
    np.add.at(
        found,
        (
            np.asarray(sources).ravel()[active],
            [lookup[tuple(t)] for t in targets[active]],
        ),
        weights[active],
    )
    np.testing.assert_allclose(found, expected, atol=8e-7)
    assert jax.jit(lambda batch: op.get_conn_compact(batch) is None)(states)


@pytest.mark.parametrize("backend", ["sector", "table"])
@pytest.mark.parametrize("dagger", [False, True])
def test_bivalent_vertex_has_zero_euclidean_generator(backend, dagger):
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=1, exact=True)
    op = EuclideanVertexConstraint(hilbert, 0, backend=backend, adjoint_flag=dagger)
    states = jnp.asarray(hilbert.all_states())
    assert isinstance(op.residual_output_support(), DiagonalSupport)
    assert op.get_conn_compact(states) is None
    np.testing.assert_array_equal(op.to_dense(), np.zeros((2, 2)))
    for state in states:
        xs, ws = op._get_conn_padded_kernel(state)
        assert xs.shape[-1] == hilbert.size
        np.testing.assert_array_equal(ws, 0)


@pytest.mark.parametrize("method", ["auto", "spectral", "srq"])
def test_volume_at_a_planar_bivalent_vertex_has_zero_action_and_zero_solve_error(
    method,
):
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=1, exact=True)
    op = VolumeOperator(hilbert, 0, method=method)
    for state in hilbert.all_states():
        targets, weights, residuals = op.row_with_diagnostics(state)
        assert targets.shape[0] == len(weights)
        np.testing.assert_array_equal(weights, 0)
        np.testing.assert_array_equal(residuals, 0)
        if method != "srq":
            assert residuals.size == 0
    with pytest.raises(ValueError, match="admissible"):
        op.fixed_sector_action(np.zeros((1, hilbert.size)))
    with pytest.raises(ValueError, match="admissible"):
        op.fixed_sector_action(np.full(hilbert.size, 2))


@pytest.mark.parametrize(
    "spins,triples",
    [
        ((1, 1, -1), ()),
        ((True, 1), ()),
        ((1, 1, 1), ((1, 0, 2, 1),)),
        ((1, 1, 1), ((0, 1, 2, -2),)),
        ((1, 1, 1), ((0, 1, 2, 1), (0, 1, 2, -1))),
    ],
)
def test_sector_action_rejects_an_ill_defined_volume_density(spins, triples):
    with pytest.raises(ValueError):
        VertexVolumeAction(spins=spins, triples=triples)


@pytest.mark.parametrize("method", ["apply_q", "apply"])
def test_volume_coefficient_vector_must_match_the_fusion_multiplicity(method):
    action = VertexVolumeAction(spins=(1, 1, 1, 1), triples=((0, 1, 2, 1),))
    assert len(action.channels) == 2
    with pytest.raises(ValueError, match="length 2"):
        getattr(action, method)(jnp.zeros(3))


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(method="inverse"),
        dict(spectral_max_dimension=-1),
        dict(spectral_max_dimension=True),
        dict(spectral_max_dimension=0.5),
    ],
)
def test_invalid_volume_method_and_sector_dimension(kwargs):
    with pytest.raises(ValueError):
        VolumeEvaluation(**kwargs)


@pytest.mark.parametrize(
    "op,kwargs",
    [
        (HolonomyOperator, dict(loop=(0, 0))),
        (HolonomyOperator, dict(loop=(True, 1, 2))),
        (HolonomyOperator, dict(loop=(0, 1))),
        (HolonomyOperator, dict(loop=(), backend="unknown")),
        (VolumeOperator, dict(vertex=0, method="unknown")),
        (EuclideanVertexConstraint, dict(vertex=0, backend="unknown")),
        (EuclideanVertexConstraint, dict(vertex=0, prefactor=np.inf)),
        (EuclideanVertexConstraint, dict(vertex=0, lapse=np.nan)),
    ],
)
def test_invalid_regulators_fail_at_construction(op, kwargs):
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=1)
    with pytest.raises((ValueError, TypeError)):
        op(hilbert, **kwargs)


def test_minimal_loop_budget_includes_the_last_admissible_loop():
    hilbert = SU2Hilbert(triangle_graph(), two_j_max=1)
    ((edges, signs, vertices, weight),) = minimal_vertex_loops(hilbert, 0, max_loops=1)
    assert len(set(edges)) == len(set(vertices)) == 3
    assert len(signs) == 3 and weight == 1
    with pytest.raises(MemoryError, match="minimal-loop"):
        minimal_vertex_loops(hilbert, 0, max_loops=0)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        (dict(edge=True), TypeError),
        (dict(edge=-1), IndexError),
        (dict(edge=3), IndexError),
        (dict(edge=1, two_a=0), ValueError),
        (dict(edge=1, two_b=True), ValueError),
    ],
)
def test_open_holonomy_requires_an_edge_and_fundamental_endpoint_labels(kwargs, error):
    hilbert = SU2PeterWeylHilbert(triangle_graph(), two_j_max=1)
    with pytest.raises(error):
        EdgeHolonomyOperator(hilbert, **kwargs)


def test_gauge_projection_requires_matching_representation_cutoffs():
    graph = triangle_graph()
    magnetic = SU2PeterWeylHilbert(graph, two_j_max=1)
    with pytest.raises(ValueError, match="cutoff"):
        EdgeHolonomyOperator(magnetic, 0).gauge_projection(
            SU2Hilbert(graph, two_j_max=2)
        )
