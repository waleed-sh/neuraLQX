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


"""Independent spin network and Peter-Weyl bases, membership, indexing and local views."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import SU2GaugeInvariantHilbert
from neuralqx.hilbert import SU2PeterWeylHilbert
from neuralqx.hilbert.su2.constraints import SU2GaugeConstraint
from neuralqx.hilbert.su2.errors import InvalidSU2CutoffError
from neuralqx.hilbert.su2.errors import SU2ChannelConstructionFailureError
from neuralqx.hilbert.su2.errors import SU2ExactEnumerationTooLargeError
from neuralqx.hilbert.su2.errors import SU2UnconstrainedNotImplementedError
from neuralqx.hilbert.su2.errors import UnsupportedRecouplingSchemeError
from neuralqx.hilbert.su2.layout import SpinNetworkLayout

from .reference import dipole_basis


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
@pytest.mark.parametrize("cutoff", [1, 2])
def test_spin_network_basis_counts_intertwiners_at_both_ends(dipole, cutoff):
    space = SU2GaugeInvariantHilbert(dipole, cutoff=cutoff, exact=True)
    expected = dipole_basis(cutoff)
    np.testing.assert_array_equal(space.all_states(), expected)
    assert space.is_indexable and space.dimension == space.n_states == len(expected)
    assert space.dimensions_pretty == str(len(expected)) and space.constrained
    assert (
        space.n_edges,
        space.tiny_size,
        space.n_vertices,
        space.n_channel_sites,
    ) == (4, 4, 2, 2)
    assert space.rectangular_dimension == (cutoff + 1) ** 4 * (2 * cutoff + 1) ** 2
    assert space.local_size == 2 * cutoff + 1
    assert space.constraint.dimension(space) == space.dimension
    grid = np.array(list(product(*(range(n) for n in space.shape))))
    physical = set(map(tuple, expected))
    observed = np.array([tuple(row) in physical for row in grid])
    np.testing.assert_array_equal(jax.jit(space.check_states)(grid), observed)
    np.testing.assert_array_equal(
        jax.vmap(space.is_gauge_invariant_state)(grid), observed
    )
    labels = np.arange(len(expected), dtype=np.int32)
    np.testing.assert_array_equal(
        jax.jit(space.states_to_numbers)(expected[::-1]), labels[::-1]
    )
    np.testing.assert_array_equal(
        jax.jit(space.numbers_to_states)(labels[:, None]), expected[:, None]
    )
    np.testing.assert_array_equal(
        space.states_to_numbers_python(expected, validate=True), labels
    )
    np.testing.assert_array_equal(space.numbers_to_states_python(0), expected[0])
    assert space.states_to_numbers(expected[-1], validate=True) == labels[-1]
    for edges in product(range(cutoff + 1), repeat=4):
        actual = space.complete_channels_for_edges(edges)
        possibilities = expected[np.all(expected[:, :4] == edges, axis=-1)]
        if len(possibilities):
            np.testing.assert_array_equal(actual, possibilities[0])
        else:
            assert actual is None
    if cutoff == 1:
        assert len(expected) == 11
        assert np.count_nonzero(np.all(expected[:, :4] == 1, axis=-1)) == 4


def test_exact_and_implicit_basis_limits(dipole):
    implicit = SU2GaugeInvariantHilbert(dipole, two_j_max=1)
    expected = dipole_basis(1)
    assert (
        implicit.dimension is None
        and not implicit.is_indexable
        and "unknown" in repr(implicit)
    )
    np.testing.assert_array_equal(implicit.all_states(max_states=11), expected)
    for op, arg in (
        (implicit.numbers_to_states, 0),
        (implicit.states_to_numbers, expected[0]),
    ):
        with pytest.raises(RuntimeError, match="exact=True"):
            op(arg)
    with pytest.raises(SU2ExactEnumerationTooLargeError):
        implicit.all_states(max_states=10)
    with pytest.raises(SU2ExactEnumerationTooLargeError):
        SU2GaugeInvariantHilbert(dipole, two_j_max=1, exact=True, max_exact_states=10)
    exact = SU2GaugeInvariantHilbert(dipole, two_j_max=1, exact=True)
    with pytest.raises(RuntimeError, match="materialize"):
        exact.all_states(max_states=10)


@pytest.mark.jaxjit
def test_doubled_spins_are_integral_before_any_basis_conversion(dipole):
    space = SU2GaugeInvariantHilbert(
        dipole, two_j_max=1, exact=True, dtype_like=jnp.float32
    )
    good = np.array([1.0, 1.0, 1.0, 1.0, 2.0, 0.0], dtype=np.float32)
    bad = np.repeat(good[None, :], 5, axis=0)
    bad[0, 0] = 0.5
    bad[1, 4] = 0.25
    bad[2, 2] = np.nan
    bad[3, 3] = np.inf
    bad[4, 0] = -1
    rows = np.concatenate((good[None, :], bad)).reshape(2, 3, 6)
    mask = [[True, False, False], [False, False, False]]
    for fn in (space.local_states_valid, space.constraint, space.is_valid):
        np.testing.assert_array_equal(jax.jit(fn)(rows), mask)
    for row in bad:
        with pytest.raises(ValueError):
            space.states_to_numbers(row, validate=True)
        assert not space.explain_invalid_state(row)["valid"]
    assert space.complete_channels_for_edges(bad[0, :4]) is None
    with pytest.raises(SU2ChannelConstructionFailureError):
        space.require_completed_state(bad[0, :4])
    np.testing.assert_array_equal(
        space.numbers_to_states(space.states_to_numbers(good, validate=True)), good
    )
    np.testing.assert_array_equal(space.require_completed_state(good[:4])[:4], good[:4])
    assert space.explain_invalid_state(good) == {"valid": True}


def test_layout_metadata_names_each_edge_end_and_channel(dipole):
    space = SU2GaugeInvariantHilbert(dipole, two_j_max=2)
    metadata = space.graph_metadata
    assert metadata.max_valence == 4
    for v, vertex in enumerate(dipole.vertices):
        expected = [
            (i, s)
            for i, e in enumerate(dipole.edges)
            for endpoint, s in ((e.start, 1), (e.end, -1))
            if endpoint == vertex
        ]
        mask = np.asarray(metadata.incident_mask[v])
        assert int(metadata.valence[v]) == len(expected)
        assert (
            list(
                zip(
                    metadata.incident_edges_padded[v, mask].tolist(),
                    metadata.incident_orient_padded[v, mask].tolist(),
                    strict=True,
                )
            )
            == expected
        )
        site = space.vertex_channel_site(vertex, 0)
        info = space.site_info(site)
        assert (site, info.kind, info.vertex_id, info.max_label) == (
            4 + v,
            "channel",
            vertex,
            4,
        )
    for i, e in enumerate(dipole.edges):
        assert space.edge_to_site(e) == space.edge_to_site(i) == i
        assert space.site_info(i).kind == "edge"
    np.testing.assert_array_equal(space.layout.site_kind, [0, 0, 0, 0, 1, 1])
    assert tuple(s.local_size - 1 for s in space.local_spaces) == tuple(
        space.model_input_metadata()["site_max_label"]
    )
    batch = np.arange(12, dtype=np.int32).reshape(2, 6)
    view = space.view(batch)
    np.testing.assert_array_equal(space.edge_spins(batch), batch[:, :4])
    np.testing.assert_array_equal(space.vertex_channels(batch), batch[:, 4:])
    np.testing.assert_array_equal(space.flatten(view), batch)
    np.testing.assert_array_equal(
        space.flatten(edge_spins=view.edge_spins, vertex_channels=view.vertex_channels),
        batch,
    )
    edges, channels = space.local_vertex_state(batch, dipole.vertices[1])
    np.testing.assert_array_equal(edges, batch[:, :4])
    np.testing.assert_array_equal(channels, batch[:, 5:])
    np.testing.assert_array_equal(
        space.edge_values(batch, dipole.edges[1]), batch[:, 1]
    )
    np.testing.assert_array_equal(space.edge_values(batch, 1), batch[:, 1])
    np.testing.assert_array_equal(
        space.local_indices_to_states(space.states_to_local_indices(batch)), batch
    )
    assert space.local_indices_to_states(batch, dtype=jnp.float32).dtype == jnp.float32
    assert space.layout == SU2GaugeInvariantHilbert(dipole, 2).layout
    assert space.layout != SU2GaugeInvariantHilbert(dipole, 1).layout
    assert space.layout != 2
    for call in (
        lambda: space.edge_to_site(4),
        lambda: space.site_info(-1),
        lambda: space.vertex_channel_site(0, 1),
        lambda: space.vertex_channel_site("missing", 0),
    ):
        with pytest.raises(IndexError):
            call()
    for fn in (
        space.view,
        space.edge_spins,
        space.vertex_channels,
        space.complete_channels_for_edges,
    ):
        with pytest.raises(ValueError):
            fn(np.zeros(2))
    with pytest.raises(ValueError):
        space.flatten(edge_spins=batch)
    assert space.explain_invalid_state(batch[0, :2])["reason"] == "shape"
    assert space.explain_invalid_state([3] * 6)["reason"] == "site_bounds"
    assert (
        space.explain_invalid_state([1, 0, 0, 0, 0, 0])["reason"]
        == "vertex_admissibility"
    )


def test_self_loop_contributes_both_an_incoming_and_an_outgoing_representation():
    a, b = (0, 0, 0), (1, 0, 0)
    space = SU2GaugeInvariantHilbert(
        Graph([(a, a), (a, b)], is_planar=True), 2, exact=True
    )
    np.testing.assert_array_equal(space.all_states(), [[0, 0], [1, 0], [2, 0]])
    np.testing.assert_array_equal(space.graph_metadata.valence, [3, 1])
    np.testing.assert_array_equal(
        space.graph_metadata.incident_edges_padded, [[0, 0, 1], [1, -1, -1]]
    )
    np.testing.assert_array_equal(
        space.graph_metadata.incident_orient_padded, [[1, -1, 1], [-1, 0, 0]]
    )
    assert space.vertex_channels(space.all_states(), 0).shape == (3, 0)


def test_illegal_recoupling_and_cutoff_metadata(triangle):
    for opts, error in [
        ({}, InvalidSU2CutoffError),
        (dict(two_j_max=1, cutoff=2), InvalidSU2CutoffError),
        (dict(two_j_max=True), InvalidSU2CutoffError),
        (dict(two_j_max=-1), InvalidSU2CutoffError),
        (
            dict(two_j_max=1, is_gauge_invariant=False),
            SU2UnconstrainedNotImplementedError,
        ),
        (dict(two_j_max=1, recoupling="other"), UnsupportedRecouplingSchemeError),
        (dict(two_j_max=1, init_warmup=-1), ValueError),
        (dict(two_j_max=1, random_init="bad"), ValueError),
        (dict(two_j_max=1, max_exact_states=0), ValueError),
    ]:
        with pytest.raises(error):
            SU2GaugeInvariantHilbert(triangle, **opts)
    for n, ids, valence, cutoff in [
        (-1, (), (), 0),
        (0, (), (), -1),
        (1, ("v",), (), 0),
    ]:
        with pytest.raises(ValueError):
            SpinNetworkLayout(
                n_edges=n, vertex_ids=ids, valence_by_vertex=valence, two_j_max=cutoff
            )
    space = SU2GaugeInvariantHilbert(triangle, 1)
    with pytest.raises(ValueError):
        SU2GaugeConstraint((), (), (), recoupling="other")
    with pytest.raises(ValueError):
        SU2GaugeConstraint((), (), (1,)).validate_hilbert(space)
    with pytest.raises(IndexError):
        SU2GaugeConstraint(((4,),), ((),), (1,) * 3).validate_hilbert(space)


@pytest.mark.jaxjit
def test_peter_weyl_basis_labels_each_matrix_element_once(triangle):
    space = SU2PeterWeylHilbert(triangle, two_j_max=3)
    triples = [
        (j, m, n)
        for j in range(4)
        for m in range(-j, j + 1, 2)
        for n in range(-j, j + 1, 2)
    ]
    labels = np.arange(len(triples), dtype=np.int32)
    assert space.local_size == 1 + 4 + 9 + 16
    assert space.dimension == len(labels) ** 3
    np.testing.assert_array_equal(jax.jit(space.encode)(*np.array(triples).T), labels)
    np.testing.assert_array_equal(
        np.stack(jax.jit(space.decode)(labels), axis=-1), triples
    )
    np.testing.assert_array_equal(space.encode(1, [-1, 1], 1), [2, 4])
    np.testing.assert_array_equal(
        space.encode([0.5, 1, 1, 4], [0, 0, 3, 0], [0, 1, 1, 0]), -1
    )
    np.testing.assert_array_equal(np.stack(space.decode(jnp.array([-1, 1.5, 30]))), -1)
    assert space.replace(two_j_max=0).dimension == 1
    with pytest.raises(TypeError):
        space.replace(not_a_parameter=1)
    with pytest.raises(ValueError):
        SU2PeterWeylHilbert(triangle, two_j_max=1, vertices=True)
    with pytest.raises(ValueError, match="int32"):
        SU2PeterWeylHilbert(triangle, two_j_max=2000)


@pytest.mark.jaxjit
@pytest.mark.installed_wheel
def test_peter_weyl_high_spin_block_boundaries_fit_int32(triangle):
    # This is the largest supported doubled-spin cutoff with int32 local indices.
    cutoff = 0
    dimension = 1
    while dimension + (cutoff + 2) ** 2 <= np.iinfo(np.int32).max:
        cutoff += 1
        dimension += (cutoff + 1) ** 2
    space = SU2PeterWeylHilbert(triangle, two_j_max=cutoff)
    assert space.local_size == dimension
    labels, triples = [], []
    for spin in (0, 1, 1200, cutoff):
        start = sum(k * k for k in range(1, spin + 1))
        for m, n in ((-spin, -spin), (-spin, spin), (spin, -spin), (spin, spin)):
            labels.append(start + (spin + m) // 2 * (spin + 1) + (spin + n) // 2)
            triples.append((spin, m, n))
    labels = np.asarray(labels, dtype=np.int32)
    np.testing.assert_array_equal(
        jax.jit(space.encode)(*np.array(triples, dtype=np.int32).T), labels
    )
    np.testing.assert_array_equal(
        np.stack(jax.jit(space.decode)(labels), axis=-1), triples
    )
    np.testing.assert_array_equal(space.decode(dimension), [-1, -1, -1])


@pytest.mark.jaxjit
def test_electric_energy_and_thermal_response_match_the_singlet_trace(dipole):
    space = SU2GaugeInvariantHilbert(dipole, 1, exact=True)
    spins = space.edge_spins(space.all_states()) / 2
    energies = jnp.sum(spins * (spins + 1), axis=-1)
    # Each active link costs j(j+1)=3/4. The three sectors have 1, 6 and 4 states.
    levels, degeneracy = np.array([0.0, 1.5, 3.0]), np.array([1, 6, 4])

    def log_z(beta):
        return jax.scipy.special.logsumexp(-beta * energies)

    log_z_response = jax.jit(jax.grad(jax.grad(log_z)))
    for beta in (0.0, 0.7, 2.0):
        weights = degeneracy * np.exp(-beta * levels)
        mean = np.average(levels, weights=weights)
        variance = np.average((levels - mean) ** 2, weights=weights)
        actual = (log_z(beta), -jax.grad(log_z)(beta), log_z_response(beta))
        np.testing.assert_allclose(
            actual, [np.log(weights.sum()), mean, variance], rtol=2e-6, atol=2e-6
        )
