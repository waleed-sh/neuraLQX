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


"""Wilson characters, open holonomies and cutoff projections."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert.su2 import SU2Hilbert
from neuralqx.lqx import LqxSU2
from neuralqx.operator.prebuilt.su2 import HolonomyOperator
from neuralqx.operator.prebuilt.su2 import VolumeOperator

from ...precision import assert_close
from .reference import generators
from .reference import triangle_graph


def test_wilson_character_fusion_adjoint_and_empty_loop():
    graph = triangle_graph()
    hilbert = SU2Hilbert(graph, two_j_max=3, exact=True)
    loop = graph.dressed_minimal_loops()[0]
    operator = HolonomyOperator(hilbert, loop)
    expected = np.diag(np.ones(3), 1) + np.diag(np.ones(3), -1)
    assert_close(operator.to_dense(), expected, atol=2e-14)
    assert operator.adjoint is operator
    assert_close(HolonomyOperator(hilbert, ()).to_dense(), 2 * np.eye(4))
    reverse = HolonomyOperator(
        hilbert, tuple(reversed(tuple(graph.edge_to_index(e) for e in loop.edges)))
    )
    assert_close(reverse.to_dense(), expected, atol=2e-14)


def test_higher_cutoff_offdiagonal_volume_and_loop(k5):
    hilbert = SU2Hilbert(k5.graph, two_j_max=2)
    state = jnp.asarray(hilbert.complete_channels_for_edges([2] * 10))
    volume = VolumeOperator(hilbert, 0)
    xp, mel = volume.get_conn_padded(state)
    assert np.count_nonzero(abs(np.asarray(mel)) > 1e-10) > 1
    assert np.asarray(hilbert.is_valid(xp)).all()
    loop = HolonomyOperator(hilbert, hilbert.graph.dressed_minimal_loops()[0])
    state = jnp.asarray(hilbert.complete_channels_for_edges([1] * 10))
    xp, mel = jax.jit(lambda op, x: op.get_conn_padded(x, use_streaming=False))(
        loop, state
    )
    assert np.asarray(hilbert.is_valid(xp)).all()
    assert np.count_nonzero(abs(np.asarray(mel)) > 1e-10) > 1


def test_peter_weyl_encoding_and_open_holonomy_against_group_multiplication():
    from scipy.linalg import expm

    from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
    from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator
    from neuralqx.utils.typing import Edge

    graph = Graph([((0, 0, 0), (1, 0, 0))])
    hilbert = SU2PeterWeylHilbert(graph, two_j_max=4)
    indices = jnp.arange(hilbert.local_size)
    spins, ms, ns = hilbert.decode(indices)
    np.testing.assert_array_equal(hilbert.encode(spins, ms, ns), indices)
    np.testing.assert_array_equal(
        hilbert.encode([2, 2, 2], [0, 1, 4], [-2, 0, 0]), [8, -1, -1]
    )
    assert int(hilbert.encode(2.5, 0, 0)) == -1
    angles = np.array([0.27, -0.51, 0.83])
    reps = [
        expm(-1j * sum(t * g for t, g in zip(angles, generators(j), strict=True)))
        for j in range(5)
    ]
    evaluated = np.array(
        [
            np.sqrt(j + 1) * reps[j][(m + j) // 2, (n + j) // 2]
            for j, m, n in zip(
                np.asarray(spins), np.asarray(ms), np.asarray(ns), strict=True
            )
        ]
    )
    for a, b in product((-1, 1), repeat=2):
        op = EdgeHolonomyOperator(hilbert, 0, two_a=a, two_b=b)
        matrix = np.asarray(op.to_dense())
        # Below the cutoff boundary the entire multiplication polynomial is retained.
        assert_close(
            evaluated @ matrix[:, np.asarray(spins) < 4],
            reps[1][(a + 1) // 2, (b + 1) // 2] * evaluated[np.asarray(spins) < 4],
            atol=8e-15,
        )
        assert_close(op.adjoint.to_dense(), matrix.conj().T, atol=2e-15)
        edge = graph.edges[0]
        reverse = EdgeHolonomyOperator(
            hilbert, Edge(edge.end, edge.start, edge.key), two_a=a, two_b=b
        )
        assert_close(reverse.to_dense(), op.matrix_adjoint_component.to_dense())
        xp, mel = jax.jit(lambda o, x: o.get_conn_padded(x, use_streaming=False))(
            op, hilbert.all_states()
        )
        assert bool(jnp.all(hilbert.is_valid(xp)))
        assert np.isfinite(mel).all()
    assert (
        np.linalg.norm(np.asarray(EdgeHolonomyOperator(hilbert, 0).to_dense())[:, 0])
        > 0
    )


def test_open_holonomy_gauge_projection_and_rejection(k5):
    from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator

    model = LqxSU2(k5)
    with pytest.raises(TypeError, match="magnetic indices"):
        EdgeHolonomyOperator(k5, 0)
    for a, b in product((-1, 1), repeat=2):
        op = model.edge_holonomy(0, two_a=a, two_b=b)
        np.testing.assert_array_equal(op.gauge_projection(k5).to_dense(), 0)
        np.testing.assert_array_equal(op.adjoint.gauge_projection(k5).to_dense(), 0)


def test_edge_components_contract_to_wilson_loop():
    from neuralqx.hilbert.su2 import SU2PeterWeylHilbert
    from neuralqx.operator.prebuilt.su2 import EdgeHolonomyOperator

    graph = triangle_graph()
    magnetic = SU2PeterWeylHilbert(graph, two_j_max=1)
    invariant = SU2Hilbert(graph, two_j_max=1, exact=True)
    states = np.asarray(magnetic.all_states())
    lookup = {tuple(s): i for i, s in enumerate(states)}
    embedding = np.zeros((len(states), 2))
    embedding[lookup[(0, 0, 0)], 0] = 1
    # The normalized character chi_1/2(g0*g1*g2) in the link basis.
    for a, b, c in product((-1, 1), repeat=3):
        labels = tuple(
            int(magnetic.encode(1, m, n)) for m, n in ((a, b), (b, c), (c, a))
        )
        embedding[lookup[labels], 1] = 2**-1.5
    assert_close(embedding.T @ embedding, np.eye(2), atol=2e-15)
    components = {
        (e, a, b): np.asarray(
            EdgeHolonomyOperator(magnetic, e, two_a=a, two_b=b).to_dense()
        )
        for e in range(3)
        for a, b in product((-1, 1), repeat=2)
    }
    loop = sum(
        components[0, a, b] @ components[1, b, c] @ components[2, c, a]
        for a, b, c in product((-1, 1), repeat=3)
    )
    assert_close(
        embedding.T @ loop @ embedding,
        HolonomyOperator(invariant, (0, 1, 2)).to_dense(),
        atol=4e-15,
    )
    for op in components.values():
        # Explicitly project the actual nonzero edge operator, not its helper.
        assert_close(embedding.T @ op @ embedding, 0, atol=1e-15)
