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


"""Distinct discrete labels and admissible exchange kernels at numerical boundaries."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.sampler import ExchangeRule
from neuralqx.sampler import MetropolisExchange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor

from ..reference import check_kernel
from ..reference import exchange_matrix
from ..reference import levels
from ..reference import path_graph


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
@pytest.mark.parametrize("pair", [(1.0, 1.000004), (1000.0, 1000.0008)])
def test_close_explicit_basis_labels_are_separate_states(factory, pair):
    space = HomogeneousDiscreteHilbert(
        path_graph(1), ExplicitLocalSpace(pair, dtype=np.float32)
    )
    sampler = factory(space, n_chains=2)
    x = jnp.asarray(pair, dtype=jnp.float32)[:, None]
    proposal, _ = sampler.rule.transition(
        sampler, None, None, None, jax.random.key(1), x
    )
    np.testing.assert_array_equal(proposal, x[::-1])


@pytest.mark.parametrize("factory", [MetropolisLocal, MetropolisNeighbor])
def test_float32_binary_flip_uses_the_two_representable_endpoints(factory):
    domain = LocalRange(10_000_000.0, 1.0, 2, dtype=np.float32)
    sampler = factory(HomogeneousDiscreteHilbert(path_graph(1), domain), n_chains=2)
    x = jnp.array([[10_000_000.0], [10_000_001.0]], jnp.float32)
    candidate, _ = sampler.rule.transition(
        sampler, None, None, None, jax.random.key(23), x
    )
    np.testing.assert_array_equal(candidate, x[::-1])


@pytest.mark.parametrize(
    "start,step,index",
    [
        (0, 1, 16_777_217),
        (37, 1, 16_777_217),
        (0, -1, 16_777_217),
        (-2_000_000_000, 100, 30_000_001),
    ],
)
def test_integer_neighbor_move_is_exact_without_floating_point_indices(
    start, step, index
):
    space = HomogeneousDiscreteHilbert(
        path_graph(1), LocalRange(start, step, index + 3, dtype=np.int32)
    )
    sampler = MetropolisNeighbor(space, n_chains=256)
    value = start + step * index
    x = jnp.full((256, 1), value, dtype=jnp.int32)
    y, correction = sampler.rule.transition(
        sampler, None, None, None, jax.random.key(5), x
    )
    assert set(np.asarray(y).ravel()) == {value - step, value + step}
    np.testing.assert_array_equal(correction, 0)


def test_uniform_local_redraw_skips_the_precise_integer_source(monkeypatch):
    index = 16_777_217
    sampler = MetropolisLocal(
        HomogeneousDiscreteHilbert(path_graph(1), LocalRange(0, 1, index + 3)),
        n_chains=2,
    )

    def draw(key, shape, minval, maxval, dtype):
        return (
            jnp.zeros(shape, dtype=dtype)
            if np.ndim(maxval) == 0
            else jnp.array([index - 1, index], dtype=dtype)
        )

    monkeypatch.setattr(jax.random, "randint", draw)
    x = jnp.full((2, 1), index, dtype=jnp.int32)
    y, _ = sampler.rule.transition(sampler, None, None, None, jax.random.key(5), x)
    np.testing.assert_array_equal(y[:, 0], [index - 1, index + 1])


def test_exchange_can_swap_distinct_nearby_float_labels():
    h = HomogeneousDiscreteHilbert(
        path_graph(2), ExplicitLocalSpace((1.0, 1.000004), dtype=np.float32)
    )
    sampler = MetropolisExchange(h, clusters=[(0, 1)], n_chains=2)
    x = jnp.array([[1.0, 1.000004], [1.000004, 1.0]], jnp.float32)
    y, c = sampler.rule.transition(sampler, None, None, None, jax.random.key(2), x)
    np.testing.assert_array_equal(y, x[:, ::-1])
    np.testing.assert_array_equal(c, 0)


@pytest.mark.parametrize("constrained", [False, True])
def test_forbidden_exchange_reflects_its_mass_without_biasing_allowed_swaps(
    constrained,
):
    clusters = [(0, 1), (1, 2), (0, 2)]
    weights = [1.0, 3.0, 5.0]
    if constrained:
        domains = [(0, 1, 2)] * 3
        h = levels(3, 3).with_constraint(
            CallableDiscreteConstraint(lambda x: x[..., 0] != 2)
        )
    else:
        domains = [(0, 1), (0, 1, 2), (1, 2)]
        spaces = HeterogeneousLocalSpace(
            edge_spaces={i: ExplicitLocalSpace(d) for i, d in enumerate(domains)}
        )
        h = HeterogeneousDiscreteHilbert(path_graph(3), spaces)
    full = np.array(list(product(range(3), repeat=3)))
    q = exchange_matrix(full, clusters, weights)
    valid = np.array(
        [
            all(xi in d for xi, d in zip(x, domains, strict=True))
            and (not constrained or x[0] != 2)
            for x in full
        ]
    )
    restricted = q[np.ix_(valid, valid)].copy()
    restricted[np.diag_indices_from(restricted)] += q[np.ix_(valid, ~valid)].sum(axis=1)
    basis = full[valid]
    sampler = MetropolisExchange(
        h, n_chains=len(basis) * 1536, clusters=clusters, probabilities=weights
    )
    check_kernel(
        sampler,
        basis,
        restricted,
        replicates=1536,
        parameters=jnp.array([-0.13, 0.27, 0.11]),
    )


@pytest.mark.parametrize("weight", [np.nan, np.inf, -np.inf, 1j])
def test_invalid_exchange_mass_rejected_at_construction(weight):
    with pytest.raises(ValueError, match="finite and positive"):
        ExchangeRule(clusters=[(0, 1)], probabilities=[weight])


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_common_exchange_weight_scale_cancels(scale):
    basis = np.array([[0, 0, 1], [0, 1, 0], [1, 0, 0]])
    clusters = [(0, 1), (1, 2)]
    weights = np.array([1.0, 3.0])
    q = exchange_matrix(basis, clusters, weights)
    sampler = MetropolisExchange(
        levels(2, 3),
        clusters=clusters,
        probabilities=scale * weights,
        n_chains=3 * 2048,
    )
    check_kernel(
        sampler, basis, q, replicates=2048, parameters=jnp.array([0.2, -0.1, 0.3])
    )


@pytest.mark.parametrize("scale", [1e-100, 1.0, 1e100])
def test_rare_swap_keeps_its_reverse_mass(monkeypatch, scale):
    sampler = MetropolisExchange(
        levels(2, 3),
        clusters=[(0, 1), (1, 2)],
        probabilities=[1e9 * scale, scale],
        n_chains=2,
    )
    x = jnp.array([[0, 1, 0], [0, 0, 1]])

    # Condition on the second cluster in both directions. Waiting for the
    # first source to draw it would take roughly a billion proposals.
    def choose(key, logits, **kwargs):
        np.testing.assert_allclose(
            np.asarray(logits[0, 1] - logits[0, 0]), -np.log(1e9), atol=2e-6
        )
        assert np.isneginf(logits[1, 0])
        return jnp.ones(2, jnp.int32)

    monkeypatch.setattr(jax.random, "categorical", choose)
    y, correction = sampler.rule.transition(
        sampler, None, None, None, jax.random.key(42), x
    )
    np.testing.assert_array_equal(y, x[::-1])
    np.testing.assert_allclose(correction, [np.log1p(1e9), -np.log1p(1e9)], atol=2e-6)


def test_globally_dominant_but_immovable_cluster_cannot_freeze_light_clusters():
    # The heavy pair has equal values on every row in this sector. The other
    # two clusters have a finite 1:3 ratio, despite their tiny absolute masses.
    basis = np.array([[0, 0, 0, 0, 1], [0, 0, 0, 1, 0], [0, 0, 1, 0, 0]])
    clusters = [(0, 1), (2, 3), (3, 4)]
    sampler = MetropolisExchange(
        levels(2, 5),
        clusters=clusters,
        probabilities=[1e280, 1e-280, 3e-280],
        n_chains=3 * 3072,
    )
    q = exchange_matrix(basis, clusters, [1.0, 1.0, 3.0])
    check_kernel(
        sampler,
        basis,
        q,
        replicates=3072,
        parameters=jnp.array([0.0, 0.0, 0.2, -0.1, 0.3]),
    )
