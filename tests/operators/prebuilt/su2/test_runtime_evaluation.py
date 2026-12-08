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


"""Hybrid dimension dispatch, eager reuse, and compact operator contracts."""

from itertools import combinations
from unittest.mock import patch

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import K5Graph
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.lqx import LqxSU2
from neuralqx.operator.prebuilt.su2 import VolumeOperator
from neuralqx.operator.prebuilt.su2._cache import cached_map
from neuralqx.operator.prebuilt.su2._cache import configure_tensor_cache
from neuralqx.operator.prebuilt.su2._cache import tensor_cache_info
from neuralqx.operator.prebuilt.su2._runtime_holonomy import solve_volume
from neuralqx.operator.prebuilt.su2._volume_compile import VolumeEvaluation

from ...precision import assert_close
from ...precision import tolerance


def test_actual_sector_dimension_controls_bounded_spectral_dispatch():
    q = jnp.diag(jnp.asarray([-2.0, 3.0, 0.0, 0.0, 0.0, 0.0]))
    v = jnp.asarray([1.0, 2.0, 0.0, 0.0, 0.0, 0.0])
    valid = jnp.asarray([True, True, False, False, False, False])
    expected = np.array([np.sqrt(2), 2 * np.sqrt(3), 0, 0, 0, 0])
    # Tiny iteration cap cannot solve two distinct nonzero eigenvalues. Auto
    # must select the actual two-dimensional block despite six padded slots.
    auto = VolumeEvaluation("auto", maxiter=1, spectral_max_dimension=2)
    assert_close(
        jax.jit(lambda b: solve_volume(lambda x: q @ x, b, 3.0, auto, valid))(v),
        expected,
        atol=1e-13,
    )
    # Above the dimension budget, no dense eigenproblem may exceed that budget.
    srq = VolumeEvaluation("auto", 128, 0.75, 1e-12, 32, 0)
    with patch(
        "jax.numpy.linalg.eigh", side_effect=AssertionError("spectral fallback")
    ):
        result = jax.jit(lambda b: solve_volume(lambda x: q @ x, b, 3.0, srq, valid))(v)
    assert_close(result, expected, atol=2e-11)
    too_small = VolumeEvaluation("auto", maxiter=1, spectral_max_dimension=1)
    failed = jax.jit(lambda b: solve_volume(lambda x: q @ x, b, 3.0, too_small, valid))(
        v
    )
    assert np.isnan(failed).all()  # no spectral fallback above the dimension limit
    for n in (-1, True, 1.5):
        with pytest.raises(ValueError):
            VolumeEvaluation("auto", spectral_max_dimension=n)


def test_automatic_backend_uses_tensor_cost_and_resource_budget():
    from neuralqx.graph import Graph
    from neuralqx.operator.prebuilt.su2._tables import CompilationBudget
    from neuralqx.operator.prebuilt.su2._tables import prefer_sector_backend

    small = SU2Hilbert(K5Graph(), two_j_max=1, exact=False, random_init="vacuum")
    assert not prefer_sector_backend(small, CompilationBudget())
    assert prefer_sector_backend(small, CompilationBudget(max_table_entries=1))
    graph = Graph([((0, 0, 0), (1, 0, 0), k) for k in range(6)])
    high_valence = SU2Hilbert(graph, two_j_max=1, exact=False, random_init="vacuum")
    assert prefer_sector_backend(high_valence, CompilationBudget())


def test_cache_budget_tokens_failures_and_jit_fallback():
    configure_tensor_cache(max_bytes=4096)
    calls = []

    def evaluate(keys, indices):
        calls.append(keys.shape)
        return (keys.astype(float) ** 2, keys[:, 0] % 2 == 0)

    keys = jnp.asarray([[2, 3], [1, 4], [2, 3]])
    try:
        first = cached_map(keys, evaluate, token=("test", 1))
        again = cached_map(keys[::-1], evaluate, token=("test", 1))
        assert len(calls) == 1
        np.testing.assert_array_equal(again[0], first[0][::-1])
        cached_map(keys, evaluate, token=("test", 2))
        assert len(calls) == 2
        assert tensor_cache_info()["bytes"] <= 4096
        assert tensor_cache_info()["evictions"] > 0
        np.testing.assert_array_equal(
            jax.jit(lambda x: cached_map(x, evaluate, token="traced"))(keys)[0],
            first[0],
        )
        info = tensor_cache_info()
        cached_map(keys, lambda k, _: jnp.full(k.shape, jnp.nan), token="failed")
        assert tensor_cache_info()["entries"] == info["entries"]
    finally:
        configure_tensor_cache()


def test_small_sector_matrix_reuse_matches_both_hamiltonian_actions():
    from scipy.special import gammaln

    from neuralqx.operator.prebuilt.su2._runtime_holonomy import _volume_matrix_bank
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import batch_adjoint_columns
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import (
        batch_hamiltonian_branches,
    )

    spins = jnp.asarray([[2, 2, 2, 2], [2, 2, 2, 2], [0, 2, 2, 2]], dtype=jnp.int64)
    paths = jnp.asarray([[2, 0, 2, 0], [2, 2, 2, 0], [0, 2, 2, 0]], dtype=jnp.int64)
    triples = tuple((*t, (-1) ** i) for i, t in enumerate(combinations(range(4), 3)))
    logs = jnp.asarray(gammaln(np.arange(4 * 4 * (2 + 2) + 32) + 1.0))
    volume = VolumeEvaluation("auto")
    settings = dict(cutoff=2, triples=triples, volume=volume)
    configure_tensor_cache()
    try:
        bank = _volume_matrix_bank(spins, logs, **settings)
        misses = tensor_cache_info()["misses"]
        _volume_matrix_bank(spins[::-1], logs, **settings)
        assert tensor_cache_info()["misses"] == misses
        assert misses < len(spins) * 4 * 2
        expected = batch_adjoint_columns(spins, paths, logs, **settings)
        actual = batch_adjoint_columns(spins, paths, logs, bank, **settings)
        for a, b in zip(
            jax.tree_util.tree_leaves(actual),
            jax.tree_util.tree_leaves(expected),
            strict=True,
        ):
            assert_close(a, b, atol=2e-13)
        for adjoint in (False, True):
            pair = dict(incoming=0, outgoing=1, adjoint=adjoint)
            columns = actual if adjoint else ()
            bank = (
                ()
                if adjoint
                else _volume_matrix_bank(
                    spins, logs, incoming=0, outgoing=1, **settings
                )
            )
            expected = batch_hamiltonian_branches(
                spins, paths, logs, columns, **pair, **settings
            )
            actual_rows = batch_hamiltonian_branches(
                spins, paths, logs, columns, bank, **pair, **settings
            )
            for a, b in zip(actual_rows, expected, strict=True):
                assert_close(a, b, atol=3e-13)
        # An explicit SRQ policy or zero budget must never build a dense bank.
        for policy in (
            VolumeEvaluation("srq"),
            VolumeEvaluation("auto", spectral_max_dimension=0),
        ):
            assert (
                _volume_matrix_bank(
                    spins, logs, cutoff=2, triples=triples, volume=policy
                )
                == ()
            )
        assert jax.jit(lambda x: _volume_matrix_bank(x, logs, **settings))(spins) == ()
    finally:
        configure_tensor_cache()


@pytest.mark.parametrize("method", ["auto", "srq"])
def test_runtime_volume_matches_independent_small_blocks_without_sector_tables(method):
    h = SU2Hilbert(K5Graph(), two_j_max=1, exact=True)
    reference = VolumeOperator(h, 0, method="spectral").to_dense()
    with patch(
        "neuralqx.operator.prebuilt.su2.volume.sector_layout",
        side_effect=AssertionError("sector enumeration"),
    ):
        op = VolumeOperator(h, 0, method=method, srq_order=128, solve_maxiter=64)
        actual = op.to_dense()
    assert_close(actual, reference, atol=3e-11 if method == "srq" else 2e-14)
    assert LqxSU2(h).volume_evaluation.method == "auto"


def test_strict_srq_volume_diagnostics_are_sector_local_and_jittable():
    h = SU2Hilbert(K5Graph(), two_j_max=4, exact=False, random_init="vacuum")
    state = jnp.asarray(h.complete_channels_for_edges([4] * h.n_edges))
    with patch(
        "neuralqx.operator.prebuilt.su2.volume.sector_layout",
        side_effect=AssertionError("tables"),
    ):
        op = VolumeOperator(h, 0, method="srq", srq_order=128, solve_maxiter=64)
    with patch(
        "jax.numpy.linalg.eigh", side_effect=AssertionError("spectral fallback")
    ):
        xp, values, residuals = jax.jit(lambda x: op.row_with_diagnostics(x))(state)
        expected_states, expected_values = op.get_conn_padded(state)
    assert residuals.shape == (257,)
    assert np.max(residuals) < tolerance(single=3e-6, double=1e-9)
    np.testing.assert_array_equal(xp, expected_states)
    assert_close(values, expected_values, atol=2e-13)
    action = op.fixed_sector_action(state)
    channel = tuple(np.asarray(state)[np.asarray(h.layout.vertex_channel_sites[0])])
    source = jax.nn.one_hot(action.channels.index(channel), len(action.channels))
    reference, _ = action.apply(source)
    actual = np.zeros(len(action.channels))
    for target, value in zip(np.asarray(xp), np.asarray(values), strict=True):
        channel = tuple(target[np.asarray(h.layout.vertex_channel_sites[0])])
        actual[action.channels.index(channel)] += value
    assert_close(actual, reference, atol=3e-11)


def test_sector_wilson_loop_matches_independent_table():
    from neuralqx.operator.prebuilt.su2 import HolonomyOperator

    h = SU2Hilbert(K5Graph(), two_j_max=1, exact=True)
    loop = next(iter(h.graph.dressed_minimal_loops()))
    expected = HolonomyOperator(h, loop, backend="table").to_dense()
    actual = HolonomyOperator(h, loop, backend="sector")
    assert_close(actual.to_dense(), expected, atol=2e-14)
    assert actual.adjoint is actual


@pytest.mark.parametrize("spins", [(1, 1, 1, 1), (2, 1, 1, 2, 2), (1, 1, 1, 1, 1, 1)])
def test_hybrid_invariant_volume_at_different_valences(spins):
    from neuralqx.operator.prebuilt.su2 import VertexVolumeAction
    from neuralqx.operator.prebuilt.su2._recoupling import density
    from neuralqx.operator.prebuilt.su2._recoupling import paths
    from neuralqx.operator.prebuilt.su2._recoupling import spectral_volume
    from neuralqx.operator.prebuilt.su2._runtime_holonomy import invariant_volume_rows

    triples = tuple(
        (*t, (-1) ** i) for i, t in enumerate(combinations(range(len(spins)), 3))
    )
    basis = paths(spins)
    keys = jnp.asarray([(*spins, *p[1:-2]) for p in basis])
    expected = spectral_volume(density(spins, triples))
    _channels, rows, valid = invariant_volume_rows(
        keys,
        degree=len(spins),
        cutoff=max(spins),
        triples=triples,
        volume=VolumeEvaluation("auto"),
    )
    assert_close(np.asarray(rows)[:, np.asarray(valid[0])], expected, atol=3e-13)
    for threshold in (0, 64):
        action = VertexVolumeAction(
            spins=spins,
            triples=triples,
            method="auto",
            spectral_max_dimension=threshold,
            order=128,
            maxiter=64,
        )
        vector = jnp.arange(1, len(basis) + 1, dtype=jnp.float64)
        actual, residuals = action.apply(vector)
        assert_close(actual, expected @ vector, atol=3e-11)
        if threshold == 0:
            assert len(residuals) == 257
        else:
            assert len(residuals) == 0


@pytest.mark.parametrize("adjoint", [False, True])
def test_compact_rows_equal_padded_rows_and_complex_gradients(adjoint):
    from neuralqx.vqs.estimators.kernels import local_values_from_compact_connections
    from neuralqx.vqs.estimators.kernels import local_values_from_connections

    h = SU2Hilbert(K5Graph(), two_j_max=1, exact=True)
    op = LqxSU2(h, hamiltonian_backend="sector").vertex_constraint(0, adjoint=adjoint)
    states = h.all_states()
    samples = jnp.asarray(
        np.asarray(states)[np.linspace(0, len(states) - 1, 8, dtype=int)]
    )
    xp, mels = op.get_conn_padded(samples)
    packed = op.get_conn_compact(samples)
    assert np.all(np.asarray(h.is_valid(packed[0])))

    def network(p, x):
        return jnp.tanh(x @ p)

    params = jnp.linspace(0.01, 0.03, h.size).astype(jnp.complex128) * (1 + 0.3j)

    def padded(p):
        return local_values_from_connections(
            network, p, samples, xp, mels, chunk_size=32
        )

    def compact(p):
        return local_values_from_compact_connections(
            network, p, samples, *packed, chunk_size=32
        )

    assert_close(compact(params), padded(params), atol=2e-13)
    a = jax.grad(lambda p: jnp.mean(abs(padded(p)) ** 2))(params)
    b = jax.grad(lambda p: jnp.mean(abs(compact(p)) ** 2))(params)
    assert_close(a, b, atol=3e-13)
