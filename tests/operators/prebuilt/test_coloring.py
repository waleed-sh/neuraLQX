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


"""Projection-valued color measurements and their joint probabilities."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt.coloring import ChargeColoringOperator
from neuralqx.operator.prebuilt.coloring import ColoringOperator
from neuralqx.operator.prebuilt.coloring import n_point_function


def space(copies, step=1):
    return U1Hilbert(
        Graph([((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0))]),
        cutoff=1,
        step=step,
        gauge_dimensions=copies,
    )


@pytest.mark.jaxjit
@pytest.mark.parametrize("copies,step", [(1, 1), (2, 1), (2, 0.5), (3, 0.5)])
@pytest.mark.parametrize("edge", [0, 1])
def test_projector_equals_the_joint_indicator_on_one_edge(copies, step, edge):
    h = space(copies, step)
    rng = np.random.default_rng(815)
    labels = np.arange(-1, 1 + step / 2, step)
    states = rng.choice(labels, size=(4, 8, h.size)).astype(h.dtype)
    color = tuple(states[0, 0].reshape(copies, 2)[:, edge].tolist())
    observable = ColoringOperator(h, edge, color)
    expected = np.all(
        states.reshape(4, 8, copies, 2)[..., edge] == np.asarray(color), axis=-1
    )
    for op in [observable, observable.adjoint, observable @ observable]:
        x, m = jax.jit(lambda a, q: a.get_conn_padded(q))(op, states)
        np.testing.assert_array_equal(x[..., 0, :], states)
        np.testing.assert_array_equal(m[..., 0], expected)
    joint = n_point_function(
        h, ChargeColoringOperator, [edge + 2 * g for g in range(copies)], color
    )
    np.testing.assert_array_equal(joint.get_conn_padded(states)[1][..., 0], expected)


@pytest.mark.parametrize("step", [1, 0.5])
def test_resolution_of_identity_and_born_probability(step):
    h = space(1, step)
    labels = np.arange(-1, 1 + step / 2, step)
    basis = np.asarray(list(product(labels, repeat=2)))
    matrices = [np.asarray(ChargeColoringOperator(h, 0, x).to_dense()) for x in labels]
    np.testing.assert_array_equal(sum(matrices), np.eye(len(basis)))
    psi = np.exp(0.3 * basis[:, 0] - 0.2j * basis[:, 1])
    for q, p in zip(labels, matrices, strict=True):
        expected = np.sum(abs(psi[basis[:, 0] == q]) ** 2) / np.vdot(psi, psi)
        np.testing.assert_allclose(np.vdot(psi, p @ psi) / np.vdot(psi, psi), expected)
        for other, m in zip(labels, matrices, strict=True):
            np.testing.assert_array_equal(p @ m, p if q == other else 0 * p)


@pytest.mark.parametrize(
    "charge,exc",
    [
        (0.5, ValueError),
        (2, ValueError),
        (np.nan, ValueError),
        (np.inf, ValueError),
        ([0], TypeError),
        (1j, TypeError),
    ],
)
def test_invalid_measurement_never_aliases_a_valid_charge(charge, exc):
    with pytest.raises(exc):
        ChargeColoringOperator(space(1), 0, charge)


def test_coincident_edges_empty_product_and_factory_validation():
    h = space(2)
    q = jnp.zeros((2, 4), jnp.int32)
    for edges, colors, expected in [
        ([], [], 1),
        ([0], [(0, 0)], 1),
        ([0, 0], [(0, 0), (0, 1)], 0),
    ]:
        op = n_point_function(h, ColoringOperator, edges, colors)
        np.testing.assert_array_equal(op.get_conn_padded(q)[1], expected)
    for call, exc in [
        (lambda: ColoringOperator(h, 2, (0, 0)), ValueError),
        (lambda: ColoringOperator(h, 0, (0,)), ValueError),
        (lambda: n_point_function(h, None, [], []), TypeError),
        (lambda: n_point_function(h, ColoringOperator, [0], []), ValueError),
        (lambda: n_point_function(h, lambda *a, **kw: 0, [0], [0]), TypeError),
        (
            lambda: n_point_function(
                h, lambda *a, **kw: ChargeColoringOperator(space(1), 0, 0), [0], [0]
            ),
            ValueError,
        ),
    ]:
        with pytest.raises(exc):
            call()
