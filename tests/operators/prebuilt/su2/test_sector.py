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


"""Cutoff-independent construction and independent audits of sector kernels."""

from itertools import combinations
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import gammaln

import jax
from neuralqx.graph import K5Graph
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.lqx import LqxSU2
from neuralqx.operator.prebuilt.su2 import _runtime_recoupling as runtime
from neuralqx.operator.prebuilt.su2._holonomy import _epsilon
from neuralqx.operator.prebuilt.su2._holonomy import loop_volume_vertex
from neuralqx.operator.prebuilt.su2._recoupling import density
from neuralqx.operator.prebuilt.su2._recoupling import paths
from neuralqx.operator.prebuilt.su2._recoupling import six_j
from neuralqx.operator.prebuilt.su2._runtime_holonomy import adjoint_columns
from neuralqx.operator.prebuilt.su2._runtime_holonomy import hamiltonian_branch
from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation

from ...precision import assert_close


def test_construction_never_enumerates_sectors_at_high_cutoffs():
    with patch(
        "neuralqx.operator.prebuilt.su2.hamiltonian.compile_loop",
        side_effect=AssertionError("cutoff-wide tables"),
    ):
        for cutoff in (4, 8):
            hilbert = SU2Hilbert(
                K5Graph(), two_j_max=cutoff, exact=False, random_init="vacuum"
            )
            model = LqxSU2(hilbert, volume_method="srq")
            objectives = model.thiemann_quadratic_constraint()
            assert len(objectives) == 5
            assert all(o.operator.adjoint_flag for o in objectives)
            assert all(o.operator._kernels[0].cutoff == cutoff for o in objectives)
            # Four-valent connections grow linearly, not cubically in cutoff.
            assert max(o.operator.max_conn_size for o in objectives) <= 192 * (
                cutoff + 1
            )
            assert all(
                not o.operator.adjoint_flag
                for o in model.thiemann_quadratic_constraint(alternative=True)
            )


@pytest.mark.parametrize(
    "spins", [(1, 1), (1, 1, 1), (2, 1, 2, 2), (1, 1, 1, 1, 1), (2, 1, 1, 1, 1, 1)]
)
def test_sector_basis_padding_is_complete(spins):
    for total in (0, 1):
        basis, valid = runtime.path_basis(jnp.asarray(spins), max(spins), total)
        actual = tuple(map(tuple, np.array(basis)[valid]))
        assert actual == paths(spins, total)
        indices, good = runtime.path_index(jnp.asarray(spins), basis, max(spins), total)
        assert np.asarray(good).all()
        np.testing.assert_array_equal(indices, np.arange(len(basis)))


def test_bounded_racah_sum_at_large_spins():
    labels = jnp.asarray([2, 4, 10, 100, 1000])
    logs = jnp.asarray(gammaln(np.arange(5000) + 1.0))
    actual = jax.jit(lambda a: runtime.six_j(a, a, 2, a, a, 2, logs))(labels)
    expected = [six_j(int(a), int(a), 2, int(a), int(a), 2) for a in labels]
    assert_close(actual, expected, rtol=2e-11, atol=1e-14)


@pytest.mark.parametrize(
    "spins", [(1, 1, 1), (2, 1, 2, 2), (1, 1, 1, 1, 1), (2, 1, 1, 1, 1, 1)]
)
def test_sparse_covariant_density_against_independent_recoupling(spins):
    triples = tuple(
        (*t, (-1) ** i) for i, t in enumerate(combinations(range(len(spins)), 3))
    )
    logs = jnp.asarray(gammaln(np.arange(160) + 1.0))

    @jax.jit
    def matrix(s):
        basis, valid, action, bound = runtime.density_action(
            s, max(spins), triples, logs
        )
        return basis, valid, jax.vmap(action)(jnp.eye(len(basis))).T, bound

    _basis, valid, actual, bound = matrix(jnp.asarray(spins))
    actual = np.asarray(actual)[np.ix_(valid, valid)]
    reference = density(spins, triples, total=1).toarray()
    assert_close(actual, reference, atol=2e-14)
    assert_close(actual, actual.conj().T, atol=1e-15)
    assert np.linalg.norm(actual, ord=2) <= float(bound) + 1e-14


@pytest.mark.parametrize("adjoint", [True, False])
def test_cutoff_four_hamiltonian_rows_match_magnetic_contractions(adjoint):
    # Shift the segment through j_max+1/2: an external cutoff projection
    # inside the commutator would fail this test.
    cutoff = 4
    spins = (4, 4, 4, 4)
    fixed = paths(spins)[2]
    incoming, outgoing = 0, 2
    changes = (-1, -1)
    target = list(spins)
    target[incoming] -= 1
    target[outgoing] -= 1
    target = tuple(target)
    triples = ((0, 1, 2, 1), (0, 1, 3, -1), (0, 2, 3, 1), (1, 2, 3, -1))
    volume = VolumeEvaluation("srq", 128, 0.75, 1e-12, 128)
    logs = jnp.asarray(gammaln(np.arange(200) + 1.0))

    @jax.jit
    def evaluate(s, p):
        columns = (
            adjoint_columns(s, p, logs, cutoff, triples, volume) if adjoint else ()
        )
        return hamiltonian_branch(
            s,
            p,
            jnp.asarray(changes),
            logs,
            columns,
            incoming=incoming,
            outgoing=outgoing,
            cutoff=cutoff,
            triples=triples,
            volume=volume,
            adjoint=adjoint,
        )

    _basis, actual, valid = evaluate(jnp.asarray(spins), jnp.asarray(fixed))
    bra, ket = (target, spins) if adjoint else (spins, target)
    expected = np.zeros((len(paths(bra)), len(paths(ket))))
    for segment in (1, 3):
        expected -= _epsilon(triples, outgoing, incoming, segment) * (
            loop_volume_vertex(bra, ket, incoming, outgoing, segment, triples, volume)
            + loop_volume_vertex(bra, ket, outgoing, incoming, segment, triples, volume)
        )
    expected *= (
        ((ket[incoming] + 1) * (ket[outgoing] + 1))
        / ((bra[incoming] + 1) * (bra[outgoing] + 1))
    ) ** 0.25
    selected = paths(spins).index(fixed)
    expected = expected[:, selected] if adjoint else expected[selected]
    assert_close(np.asarray(actual)[valid], expected, atol=3e-11)
    assert np.isfinite(actual).all()
    assert np.max(abs(np.asarray(actual)[valid])) > 1e-3


def test_failed_runtime_srq_solve_is_not_accepted():
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import solve_volume

    q = jnp.asarray(
        density((2, 2, 2, 3), ((0, 1, 2, 1), (1, 2, 3, -1)), total=1).toarray()
    )
    vector = jnp.arange(1, len(q) + 1, dtype=jnp.float64)
    bound = jnp.max(jnp.sum(abs(q), axis=-1))
    result = jax.jit(
        lambda x: solve_volume(
            lambda y: q @ y, x, bound, VolumeEvaluation("srq", maxiter=1)
        )
    )(vector)
    assert np.isnan(result).all()


def test_batched_volume_column_reuse_preserves_sample_order():
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import batch_adjoint_columns
    from neuralqx.operator.prebuilt.su2._tables import vertex_data

    hilbert = SU2Hilbert(K5Graph(), two_j_max=4, exact=False, random_init="vacuum")
    triples = jnp.asarray(vertex_data(hilbert, 0)[3])
    sectors = ((4, 3, 2, 1), (4, 4, 4, 4), (1, 1, 1, 1), (0, 0, 0, 0))
    rng = np.random.default_rng(4)
    # Non-divisible batch size, repeated keys, reordered keys and a zero block.
    selection = rng.integers(0, len(sectors), size=67)
    spins = jnp.asarray([sectors[i] for i in selection])
    channels = jnp.asarray([paths(sectors[i])[-1] for i in selection])
    logs = jnp.asarray(gammaln(np.arange(200) + 1.0))
    volume = VolumeEvaluation("srq", 128, 0.75, 1e-12, 128)
    expected = jax.vmap(lambda s, p: adjoint_columns(s, p, logs, 4, triples, volume))(
        spins, channels
    )
    actual = batch_adjoint_columns(
        spins, channels, logs, cutoff=4, triples=triples, volume=volume
    )
    for a, b in zip(
        jax.tree_util.tree_leaves(actual),
        jax.tree_util.tree_leaves(expected),
        strict=True,
    ):
        assert_close(a, b, atol=2e-12)
        assert np.isfinite(a).all()


@pytest.mark.parametrize("adjoint", [False, True])
def test_assembled_sector_rows_on_mixed_spin_networks(adjoint):
    from neuralqx.graph import Graph
    from neuralqx.operator.prebuilt.su2 import EuclideanVertexConstraint

    # Two independent triangle fluxes meet at a spatial four-valent vertex.
    # Enumerate both central intertwiners while keeping the enclosing JIT small.
    a, b, c, d, e = (0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (-1, -1, -1)
    graph = Graph([(a, b), (b, c), (c, a), (a, d), (d, e), (e, a)], is_planar=False)
    vertex = next(v for v in graph.vertices if len(graph.edges_at(v)) == 4)
    hilbert = SU2Hilbert(graph, two_j_max=1, exact=True)
    states = np.asarray(hilbert.all_states())
    selected = np.resize(np.arange(len(states)), 36)
    samples = states[selected]
    reference = EuclideanVertexConstraint(
        hilbert, vertex, backend="table", adjoint_flag=adjoint
    )
    expected = np.asarray(reference.to_dense())[selected]
    actual = EuclideanVertexConstraint(
        hilbert,
        vertex,
        backend="sector",
        volume_method="srq",
        srq_order=128,
        srq_maxiter=128,
        adjoint_flag=adjoint,
    )

    # Cover shared local JIT dispatch and the optional enclosing whole-operator
    # jit. Both must implement the same matrix, including duplicate connections.
    def evaluate(x):
        return actual.get_conn_padded(x, use_streaming=False)

    for dispatch in (evaluate, jax.jit(evaluate)):
        with patch(
            "jax.numpy.linalg.eigh", side_effect=AssertionError("spectral fallback")
        ):
            xp, mels = dispatch(jnp.asarray(samples))
            assert np.isfinite(mels).all()
        assert np.asarray(hilbert.is_valid(xp)).all()
        lookup = {tuple(s): i for i, s in enumerate(states)}
        rows = np.zeros_like(expected)
        for r, (connected, values) in enumerate(
            zip(np.asarray(xp), np.asarray(mels), strict=True)
        ):
            for state, value in zip(connected, values, strict=True):
                rows[r, lookup[tuple(state)]] += value
        assert_close(rows, expected, atol=2e-10)
    assert np.count_nonzero(abs(expected) > 1e-8) > 10


@pytest.mark.parametrize("segment", range(4))
def test_srq_covariant_columns_in_mixed_cutoff_four_sectors(segment):
    from itertools import product

    from neuralqx.operator.prebuilt.su2._recoupling import fusion
    from neuralqx.operator.prebuilt.su2._recoupling import overlap
    from neuralqx.operator.prebuilt.su2._recoupling import spectral_volume
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import volume_column
    from neuralqx.operator.prebuilt.su2._tables import vertex_data

    hilbert = SU2Hilbert(K5Graph(), two_j_max=4, exact=False, random_init="vacuum")
    triples = vertex_data(hilbert, 0)[3]
    rng = np.random.default_rng(901)
    admissible = [s for s in product(range(5), repeat=4) if paths(s)]
    sectors = [
        admissible[i] for i in rng.choice(len(admissible), size=32, replace=False)
    ]
    source_paths = [paths(s)[rng.integers(len(paths(s)))] for s in sectors]
    logs = jnp.asarray(gammaln(np.arange(160) + 1.0))
    settings = VolumeEvaluation("srq", 128, 0.75, 1e-12, 128)
    for shift in (-1, 1):
        evaluate = jax.jit(
            jax.vmap(
                lambda s, p, shift=shift: volume_column(
                    s,
                    p,
                    logs,
                    segment=segment,
                    shift=shift,
                    cutoff=4,
                    triples=triples,
                    volume=settings,
                )
            )
        )
        columns = np.asarray(evaluate(jnp.asarray(sectors), jnp.asarray(source_paths)))
        assert np.isfinite(columns).all()
        for column, spins, source in zip(columns, sectors, source_paths, strict=True):
            modified = list(spins)
            modified[segment] += shift
            if modified[segment] < 0:
                np.testing.assert_array_equal(column, 0.0)
                continue
            modified = tuple(modified)
            _, valid = runtime.path_basis(jnp.asarray(modified), 5, 1)
            fusion_map = {segment: fusion(spins[segment], modified[segment], -1)}
            rhs = np.asarray(
                [
                    overlap(modified, p, spins, source, fusion_map, bra_m=-1)
                    for p in paths(modified, 1)
                ]
            )
            expected = spectral_volume(density(modified, triples, total=1)) @ rhs
            assert_close(column[valid], expected, atol=1e-10)
