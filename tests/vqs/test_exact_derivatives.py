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


"""Compare every estimator family with explicit sums and coordinate differences."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.config import config
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from neuralqx.vqs.estimators.sharded import model_work_layout
from neuralqx.vqs.expectation.gradients import _compact_squares
from tests.operators.reference import MatrixRows

from .reference import check_estimate
from .reference import check_forces
from .reference import check_owned
from .reference import state_and_batch

pytestmark = pytest.mark.jaxjit


class _CompactRows(MatrixRows):
    def get_conn_compact(self, states):
        x, m = self.get_conn_padded(states)
        i, j = np.nonzero(np.asarray(m))
        return x[i, j], m[i, j], jnp.asarray(i)


def check_compact_squares(width, mixed):
    """Different row capacities must not specialize the whole gradient."""
    state, (a, b, c), params, labels = state_and_batch(
        chains=max(2, jax.device_count()), width=width, power=1.25
    )
    a = _CompactRows(a.hilbert, a.matrix)
    if not mixed:
        b = _CompactRows(b.hilbert, b.matrix)
    check_estimate(
        (state, (a, b, c), params, labels),
        "separate-squares",
        importance=False,
        power=1.25,
        covariance=False,
        operator_sharding=False,
        chunk_size=5,
    )
    flat = state.samples.reshape(-1, 1)
    layout = model_work_layout(flat, state.variables)
    connections = tuple(
        prepare_discrete_connections(
            op, flat, operator_streaming=False, operator_streaming_chunk_size=None
        )
        for op in (a, b)
    )
    assert connections[0][2] is not None
    assert (connections[1][2] is None) == mixed
    stats, gradient = _compact_squares(
        state, flat, connections, labels.shape, 5, layout
    )
    with jax.no_tracing():
        again, reverse = _compact_squares(
            state, flat, connections[::-1], labels.shape, 5, layout
        )
    check_owned(again.mean, np.asarray(stats.mean))
    for key in gradient:
        for a, b in zip(
            gradient[key].addressable_shards,
            reverse[key].addressable_shards,
            strict=True,
        ):
            assert a.index == b.index
            np.testing.assert_allclose(a.data, b.data, atol=1e-6)


@pytest.mark.parametrize("mixed", [False, True])
def test_compact_squares_share_compilation_across_capacity_permutations(mixed):
    check_compact_squares(1, mixed)


@pytest.mark.parametrize(
    "kind",
    [
        "hermitian",
        "hermitian-sequence",
        "nonhermitian",
        "adjoint-sequence",
        "square",
        "separate-squares",
        "coherent-square",
        "inverse",
        "inverse-square",
        "nested",
        "linear-complex",
        "complex-scaled-square",
        "mixed-actions",
        "penalty-sequence",
    ],
)
@pytest.mark.parametrize("importance", [False, True], ids=["Born", "fixed-proposal"])
def test_dense_values_variance_and_each_cartesian_derivative(kind, importance):
    case = state_and_batch(importance=importance, chains=2)
    check_estimate(case, kind, importance=importance, chunk_size=5)


@pytest.mark.parametrize(
    "kind", ["hermitian", "hermitian-sequence", "inverse", "nested"]
)
@pytest.mark.parametrize("importance", [False, True])
def test_complex_covariance_on_mixed_real_and_nonholomorphic_parameters(
    kind, importance
):
    case = state_and_batch(importance=importance, chains=2)
    check_forces(case, kind, chunk_size=5)


@pytest.mark.parametrize(
    "kind", ["hermitian", "nonhermitian", "coherent-square", "nested"]
)
@pytest.mark.parametrize(
    "importance", [False, True], ids=["tempered", "corrected-to-Born"]
)
def test_nonborn_density_and_score_contribution(kind, importance):
    case = state_and_batch(importance=importance, power=1.25, log_shift=170.0)
    check_estimate(case, kind, importance=importance, power=1.25, covariance=False)


@pytest.mark.parametrize(
    "kind", ["hermitian", "nonhermitian", "separate-squares", "inverse-square"]
)
@pytest.mark.parametrize("importance", [False, True])
def test_compaction_and_streaming_preserve_interference_and_derivatives(
    kind, importance
):
    # These 192 rows exceed the planner's small-batch fallback even for one
    # three-column action. Other device layouts run the ordinary streaming path.
    case = state_and_batch(importance=importance, chains=32, log_shift=-170.0)
    with config.patch(experimental_connection_deduplication=True):
        check_estimate(
            case,
            kind,
            importance=importance,
            covariance=False,
            connection_deduplication=True,
            operator_streaming=True,
            operator_streaming_chunk_size=2,
            chunk_size=5,
        )
