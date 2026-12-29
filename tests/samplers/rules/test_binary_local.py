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


"""Exact one-site proposals for arbitrary two-label domains."""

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
from neuralqx.sampler import MetropolisLocal

from ..reference import check_kernel
from ..reference import path_graph
from ..reference import single_site_proposal
from .test_custom_domains import PowersOfTwo


def test_binary_tables_draw_only_the_site_and_need_no_domain_search(monkeypatch):
    from neuralqx.sampler.rules.local import rule

    sampler = MetropolisLocal(
        _space(ExplicitLocalSpace((7, -4)), ExplicitLocalSpace((5, 3))),
        n_chains=2,
    )
    draws = []

    def choose(key, shape, minval, maxval, dtype):
        draws.append((shape, minval, maxval))
        return jnp.asarray([0, 1], dtype=dtype)

    def unexpected(*args):
        pytest.fail("A binary flip should not construct the general candidate table")

    monkeypatch.setattr(jax.random, "randint", choose)
    monkeypatch.setattr(rule, "local_value_table", unexpected)
    x = jnp.asarray([[7, 5], [-4, 3]], dtype=jnp.int32)
    y, correction = sampler.rule.transition(sampler, None, None, None, jax.random.key(42), x)
    assert draws == [((2,), 0, 2)] and correction is None
    np.testing.assert_array_equal(y, [[-4, 5], [-4, 5]])


def _space(*domains, constraint=None):
    return HeterogeneousDiscreteHilbert(
        path_graph(len(domains)),
        HeterogeneousLocalSpace(edge_spaces=dict(enumerate(domains))),
        constraint=constraint,
    )


@pytest.mark.parametrize(
    "pair, dtype",
    [
        ((127, -128), np.int8),
        ((255, 1), np.uint8),
        ((1.0, np.nextafter(np.float32(1), np.float32(2))), np.float32),
        ((1e30, -0.5), np.float32),
    ],
)
def test_flip_selects_the_stored_other_label_and_preserves_seeded_sites(pair, dtype):
    space = HomogeneousDiscreteHilbert(path_graph(3), ExplicitLocalSpace(pair, dtype=dtype))
    x = jnp.asarray(list(product(pair, repeat=3)), dtype=dtype)
    sampler = MetropolisLocal(space, n_chains=len(x))
    key = jax.random.key(42)

    def propose(k, rows):
        return sampler.rule.transition(sampler, None, None, None, k, rows)

    # Table domains historically used the first subkey to choose the site.
    sites = jax.random.randint(jax.random.split(key)[0], (len(x),), 0, 3, dtype=jnp.int32)
    expected = np.array(x)
    for row, col in enumerate(np.asarray(sites)):
        expected[row, col] = pair[1] if expected[row, col] == dtype(pair[0]) else pair[0]
    for run in (propose, jax.jit(propose)):
        y, correction = run(key, x)
        assert y.dtype == x.dtype and correction is None
        np.testing.assert_array_equal(y, expected)
        np.testing.assert_array_equal(run(key, y)[0], x)


@pytest.mark.parametrize("constrained", [False, True])
def test_mixed_binary_domains_preserve_proposals_and_detailed_balance(constrained):
    def allowed(x):
        return (x[..., 0] != 3) | (x[..., 1] == -2)

    space = _space(
        ExplicitLocalSpace((3, -1)),
        LocalRange(4, -6, 2),
        PowersOfTwo(2),
        constraint=CallableDiscreteConstraint(allowed) if constrained else None,
    )
    basis, q = single_site_proposal(
        ((3, -1), (4, -2), (1, 2)),
        "local",
        lambda x: not constrained or x[0] != 3 or x[1] == -2,
    )
    sampler = MetropolisLocal(space, n_chains=len(basis) * 1024)
    check_kernel(sampler, basis, q, replicates=1024, parameters=jnp.asarray([0.11, -0.08, 0.13]))
