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


"""Weighted exchange proposals, conserved populations, and graph-distance support."""

from itertools import permutations

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.sampler import ExchangeRule
from neuralqx.sampler import MetropolisExchange

from ..reference import check_kernel
from ..reference import exchange_matrix
from ..reference import levels
from ..reference import path_graph


@pytest.mark.parametrize("population", [(0, 0, 1, 1), (0, 1, 1, 2), (1, 1, 1, 1)])
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize(
    "clusters",
    [((0, 1), (1, 2), (2, 3)), ((0, 1), (1, 0), (0, 3), (1, 3))],
    ids=["chain", "parallel-and-isolated"],
)
def test_exchange_law_in_each_population_sector(population, weighted, clusters):
    basis = np.array(sorted(set(permutations(population))))
    weights = np.arange(1, len(clusters) + 1) if weighted else np.ones(len(clusters))
    q = exchange_matrix(basis, clusters, weights)
    sampler = MetropolisExchange(
        levels(3, 4),
        n_chains=len(basis) * 2048,
        clusters=clusters,
        probabilities=weights if weighted else None,
    )
    check_kernel(
        sampler,
        basis,
        q,
        replicates=2048,
        parameters=jnp.asarray([0.1, -0.23, 0.07, 0.12]),
    )


@pytest.mark.parametrize("entity,size", [("vertex", 5), ("edge", 4)])
@pytest.mark.parametrize("distance", [1, 2, 4, 10])
def test_graph_clusters_have_exact_path_metric(entity, size, distance):
    graph = path_graph(4)
    rule = ExchangeRule(graph=graph, d_max=distance, entity=entity)
    expected = {
        (i, j) for i in range(size) for j in range(i + 1, size) if j - i <= distance
    }
    assert set(map(tuple, rule.clusters)) == expected


@pytest.mark.parametrize(
    "kwargs,match",
    [
        ({}, "clusters or a graph"),
        ({"clusters": [(0, 1)], "graph": path_graph(2)}, "not both"),
        ({"clusters": []}, "at least one"),
        ({"clusters": [(1, 1)]}, "distinct"),
        ({"graph": path_graph(2), "entity": "face"}, "entity"),
        ({"graph": path_graph(2), "d_max": 0}, "positive"),
        ({"clusters": [(0, 1)], "probabilities": [1, 1]}, "one entry"),
        ({"clusters": [(0, 1)], "probabilities": [0]}, "positive"),
        ({"clusters": [(0, 9)]}, "flat Hilbert sites"),
    ],
)
def test_invalid_exchange_geometry_or_weights(kwargs, match):
    with pytest.raises(ValueError, match=match):
        MetropolisExchange(levels(2, 2), **kwargs)
