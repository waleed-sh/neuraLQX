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


"""Compare leakage, nodes and interference under nonuniform external proposals."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import InverseExpectationCost
from tests.operators.embedding.test_residual import matrix_problem

from .projected import check_projected_penalties
from .reference import inverse

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("importance", [False, True])
def test_projected_penalty_sequence_includes_norm_at_the_vacuum(importance):
    check_projected_penalties(importance=importance, chains=2, width=1)


@pytest.mark.parametrize(
    "mode,compact", [("opaque", False), ("certified", True), ("structural", False)]
)
@pytest.mark.parametrize("part", ["all", "retained", "outgoing"])
def test_wrapped_embedded_action_with_nodes_against_dense_rows_and_finite_differences(
    mode, compact, part
):
    v, spec, _ = matrix_problem(mode, compact, n=12, probes=None, part=part)
    counts = np.array([2, 1, 4, 3])
    labels = np.repeat(np.arange(4, dtype=np.int32), counts).reshape(2, 5)
    v.set_samples(
        jnp.asarray(labels[..., None]),
        log_density=jnp.asarray(np.log(counts)[labels] + 13),
    )
    operator = InverseExpectationCost(spec, factor=1.7, alpha=0.6, eps=0.025)
    embedding = np.array([4, 0, 6, 2])
    matrix = np.asarray(spec.operator.matrix)[:, embedding]
    inside = np.isin(np.arange(8), embedding)
    selected = {"retained": inside, "outgoing": ~inside, "all": np.ones(8, bool)}[part]
    p = {k: np.asarray(t, dtype=float) for k, t in v.parameters.items()}

    def objective(q):
        psi = np.exp(q["a"] + 1j * q["b"])
        psi[2] = 0
        norm = np.linalg.norm(matrix[selected] @ psi) ** 2 / np.vdot(psi, psi).real
        return inverse(norm)

    stats, grad = v.expect_and_grad(operator)
    np.testing.assert_allclose(stats.mean, objective(p), atol=3e-6)
    np.testing.assert_allclose(v.expect(operator).mean, objective(p), atol=3e-6)
    for key in p:
        derivatives = []
        for step in np.eye(4) * 2e-5:
            derivatives.append(
                (
                    objective(dict(p, **{key: p[key] + step}))
                    - objective(dict(p, **{key: p[key] - step}))
                )
                / 4e-5
            )
        np.testing.assert_allclose(grad[key], derivatives, atol=2e-5)
        assert abs(float(grad[key][2])) < 2e-6
    with pytest.raises(ValueError, match="residual"):
        v.expect_and_forces(spec)
