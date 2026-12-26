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


"""Exercise the eager single-device planner through public and compiled calls."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.config import config
from neuralqx.operator import Squared
from neuralqx.vqs.estimators.connectivity import prepare_connections
from neuralqx.vqs.estimators.connectivity import prepare_estimator
from tests.operators.precision import assert_close
from tests.operators.reference import A
from tests.operators.reference import MatrixRows

from .reference import cost
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


class CompactRows(MatrixRows):
    def get_conn_compact(self, x):
        states, weights = self.get_conn_padded(x)
        rows, cols = jnp.nonzero(weights)
        return states[rows, cols], weights[rows, cols], rows


class CustomSquare(Squared):
    pass


@pytest.mark.parametrize(
    "kind", ["repeated", "coherent-cancellation", "independent", "diagonal"]
)
def test_sorted_plan_shares_identical_connections_without_merging_independent_observables(
    kind,
):
    if jax.device_count() != 1:
        pytest.skip("deduplication requires a single-device runtime")
    v, (a, _, _), p, labels = state_and_batch(importance=True, chains=32)
    a = CompactRows(a.hilbert, a.matrix)
    psi = wave(p)
    action = A @ psi / psi
    if kind == "repeated":
        op = (a, a, a.squared())
        expected = 2 * action + abs(action) ** 2
    elif kind == "coherent-cancellation":
        op = (a - a).squared()
        expected = np.zeros(3)
    elif kind == "independent":
        op = (a.squared(), a.squared(), (-a).squared())
        expected = 3 * abs(action) ** 2
    else:
        op = a.replace(matrix=jnp.diag(jnp.array([2.0, -3.0, 0.5]))).squared()
        expected = np.array([4.0, 9.0, 0.25])
    with config.patch(experimental_connection_deduplication=True):
        plan = prepare_estimator(op, v.samples)
        assert plan is not None
        if kind in ("diagonal", "coherent-cancellation"):
            assert plan.n_unique == 0
        actual = plan.evaluate(
            v.apply_variables_kernel,
            v.variables,
            v.samples.reshape(-1, 1),
            chunk_size=2,
        )
        assert_close(actual, expected[labels.ravel()], rtol=2e-12, atol=2e-12)
        assert_close(
            v.expect(op).mean,
            (abs(psi) ** 2 @ expected) / sum(abs(psi) ** 2),
            rtol=2e-12,
            atol=2e-12,
        )


def test_user_wrappers_and_outer_jit_keep_estimator_semantics():
    v, (a, _, c), _, _ = state_and_batch(chains=32)
    with config.patch(experimental_connection_deduplication=True):
        assert prepare_estimator(cost(c), v.samples) is None
        assert prepare_estimator(CustomSquare(a), v.samples) is None
        assert prepare_estimator(a, v.samples, enabled=False) is None

        def under_jit(x):
            return (
                prepare_connections(
                    a.hilbert, x, x, jnp.ones(len(x)), jnp.arange(len(x))
                )
                is None
            )

        assert jax.jit(under_jit)(v.samples.reshape(-1, 1))
