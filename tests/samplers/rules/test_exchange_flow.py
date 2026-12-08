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


"""Property tests for reverse proposal normalizers on overlapping weighted clusters."""

import jax.numpy as jnp
import numpy as np
from hypothesis import given
from hypothesis import strategies as st

import jax
from neuralqx.sampler import ExchangeRule
from neuralqx.sampler.rules.exchange.kernel import exchange_one

PAIRS = ((0, 1), (1, 0), (0, 2), (1, 2), (2, 3), (3, 4), (1, 4))
LAYOUT = ExchangeRule(clusters=PAIRS)


@jax.jit
def all_swaps(x, weights):
    left, right = jnp.asarray(LAYOUT.site_i), jnp.asarray(LAYOUT.site_j)
    active = jnp.where(x[left] != x[right], weights, 0.0)

    def swap(which):
        return exchange_one(
            site_i=left,
            site_j=right,
            incident_clusters=jnp.asarray(LAYOUT.incident_clusters),
            incident_valid=jnp.asarray(LAYOUT.incident_valid),
            probabilities=weights,
            sigma=x,
            weights=active,
            weight_sum=jnp.sum(active),
            cluster=which,
        )

    return jax.vmap(swap)(jnp.arange(len(PAIRS)))


@given(
    labels=st.lists(st.integers(-2, 2), min_size=5, max_size=5),
    weights=st.lists(st.integers(1, 63), min_size=len(PAIRS), max_size=len(PAIRS)),
)
def test_every_movable_cluster_has_the_exact_reverse_to_forward_ratio(labels, weights):
    x = np.asarray(labels)
    w = np.asarray(weights, dtype=np.float32)
    moved, corrections = all_swaps(jnp.asarray(x), jnp.asarray(w))
    total = sum(p for (i, j), p in zip(PAIRS, w, strict=True) if x[i] != x[j])
    for pair, row, log_ratio in zip(PAIRS, moved, corrections, strict=True):
        i, j = pair
        if x[i] == x[j]:
            continue
        expected = x.copy()
        expected[i], expected[j] = x[j], x[i]
        reverse = sum(
            p for (a, b), p in zip(PAIRS, w, strict=True) if expected[a] != expected[b]
        )
        np.testing.assert_array_equal(row, expected)
        np.testing.assert_allclose(log_ratio, np.log(total / reverse), atol=7e-7)
