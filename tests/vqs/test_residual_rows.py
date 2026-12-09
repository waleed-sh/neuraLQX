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


"""Exact residual support with empty rows, cancelling paths and large label alphabets."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.operator import FullResidual
from neuralqx.operator import ReciprocalSupport
from neuralqx.operator import SiteSupport
from neuralqx.vqs.estimators.residual import _coalesce_flat
from neuralqx.vqs.estimators.residual import _draw
from neuralqx.vqs.estimators.residual import _sort_keys
from neuralqx.vqs.estimators.residual import _unique_rows
from neuralqx.vqs.estimators.residual_covered import _lookup
from tests.operators.reference import MatrixRows

from .reference import state_and_batch

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("importance", [False, True])
@pytest.mark.parametrize("reciprocal", [False, True])
def test_identity_embedding_cannot_leak_even_with_nontrivial_operator(
    importance, reciprocal
):
    v, (a, _, _), _, _ = state_and_batch(importance=importance)
    support = ReciprocalSupport() if reciprocal else SiteSupport(a.hilbert, ((0,),))
    spec = FullResidual(
        a,
        BasisEmbedding(a.hilbert, a.hilbert),
        part="outgoing",
        n_probes=None,
        output_proposal=support,
    )
    stats, g = v.expect_and_grad(spec)
    assert stats.mean == 0 and stats.variance == 0
    assert all(np.all(np.asarray(x) == 0) for x in jax.tree.leaves(g))
    if not importance:
        empty = jnp.empty((1, 0, 1), jnp.int32)
        with pytest.raises(ValueError, match="nonempty"):
            v.expect(spec, samples=empty)
        tempered = state_and_batch(power=1.5)[0]
        with pytest.raises(ValueError, match="Born"):
            tempered.expect(spec)


@pytest.mark.parametrize("compact", [False, True])
def test_residual_under_duplicate_connections_and_an_identically_zero_action(compact):
    from tests.operators.embedding.test_residual import CompactMatrixRows

    v, (a, _, _), _, _ = state_and_batch(importance=True)
    zero = jnp.zeros((3, 3), jnp.complex64)
    op = (
        CompactMatrixRows(a.hilbert, zero, zero, False)
        if compact
        else MatrixRows(a.hilbert, zero)
    )
    spec = FullResidual(
        op,
        BasisEmbedding(a.hilbert, a.hilbert),
        n_probes=None,
        output_proposal=ReciprocalSupport(),
    )
    stats, g = v.expect_and_grad(spec)
    np.testing.assert_array_equal(stats.mean, 0)
    for leaf in jax.tree.leaves(g):
        np.testing.assert_array_equal(leaf, np.zeros(leaf.shape))


def test_empty_physical_row_has_zero_share_for_every_query_and_output_draw():
    rows = jnp.array([[2], [1], [2]])
    states = jnp.empty((0, 1), jnp.int32)
    weights = jnp.empty(0, jnp.complex64)
    owners = jnp.empty(0, jnp.int32)
    x, m, o = _coalesce_flat(states, weights, owners, rows, ranges=None)
    assert x.shape == (0, 1) and m.shape == o.shape == (0,)
    for direct in (True, False):
        got = _lookup(x, m, o, rows, jnp.arange(3), direct=direct, ranges=None)
        np.testing.assert_array_equal(got, np.zeros(3))
    selected, factors = _draw(
        rows, x, m, o, jax.random.key(42), 0, n_outputs=2, exhaustive=False
    )
    np.testing.assert_array_equal(selected, np.repeat(rows, 2, axis=0))
    np.testing.assert_array_equal(factors, np.zeros(6))


@pytest.mark.parametrize(
    "ranges,raw",
    [
        (((-7, 1, 1), (3, -1, 4)), [[-7, 1], [-7, 0], [-7, 3], [-7, 1]]),
        (((-100, 1, 1 << 20), (1, 3, 1 << 17)), [[1, 22], [-90, 58], [-90, 1], [1, 1]]),
        (((0, 1, 1 << 33),), [[5], [7], [2], [5]]),
        (((0, 0.5, 9),), [[0.5], [1.5], [0], [0.5]]),
        (None, [[2], [1], [2], [4]]),
    ],
)
def test_sort_keys_never_merge_different_physical_states_or_change_lexicographic_order(
    ranges, raw
):
    states = np.asarray(raw)
    keys = np.asarray(_sort_keys(jnp.asarray(states), ranges))

    def order(a):
        return np.lexsort(a.T[::-1])

    np.testing.assert_array_equal(order(keys), order(states))
    np.testing.assert_array_equal(
        (keys[:, None, :] == keys[None, :, :]).all(-1),
        (states[:, None, :] == states[None, :, :]).all(-1),
    )
    unique, inverse, *_ = _unique_rows(jnp.asarray(states))
    np.testing.assert_array_equal(unique[inverse], states)


def test_empty_site_basis_has_one_configuration_regardless_of_batch_multiplicity():
    states = jnp.empty((7, 0), jnp.int32)
    unique, inverse, *_ = _unique_rows(states)
    assert unique.shape == (1, 0)
    np.testing.assert_array_equal(inverse, np.zeros(7))
