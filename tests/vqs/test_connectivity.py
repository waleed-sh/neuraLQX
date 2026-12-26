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


"""Physical interference and plan reuse with duplicate, diagonal and padded paths."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.vqs.estimators.connectivity import prepare_connections
from tests.operators.precision import assert_close
from tests.operators.reference import levels

pytestmark = pytest.mark.jaxjit


def log_table(table, rows):
    return table[rows[..., 0]]


@pytest.mark.parametrize("cancel", [True, False])
@pytest.mark.parametrize("chunk", [None, 1, 3])
def test_shared_targets_sum_amplitudes_only_within_the_same_owner_and_square(
    chunk, cancel
):
    x = np.array([[0], [1], [2], [0]], np.int32)
    groups = (False, True, True)
    coefficients = np.array([0.5, 1.25, -0.3])
    entries = []
    for group in range(len(groups)):
        for i, (s,) in enumerate(x):
            t = (s + 1) % 3
            entries.extend(
                [
                    (group * len(x) + i, s, 1j * (1 + i)),
                    (group * len(x) + i, t, 2 - group * 1j),
                    (group * len(x) + i, t, -(2 - group * 1j) if cancel else (-1 + 1j)),
                    (group * len(x) + i, 99, 0),
                ]
            )
    # Non-contiguous sources and invalid padding labels cannot affect coalescing.
    rng = np.random.default_rng(42)
    rng.shuffle(entries)
    owners, targets, mel = map(np.asarray, zip(*entries, strict=True))
    plan = prepare_connections(
        levels(),
        jnp.asarray(x),
        jnp.asarray(targets[:, None], dtype=jnp.int32),
        jnp.asarray(mel),
        jnp.asarray(owners, dtype=jnp.int32),
        squared=groups,
        coefficients=coefficients,
    )
    assert plan.n_unique == (0 if cancel else 3)
    for z in [
        np.array([0.1 + 0.4j, 0.3 - 0.9j, -0.2j]),
        np.array([-0.7j, -0.8 + 0.2j, 1.3j]),
    ]:
        psi = np.exp(z)
        action = np.zeros((len(groups), len(x)), dtype=complex)
        for owner, t, w in entries:
            if w:
                group, i = divmod(owner, len(x))
                action[group, i] += w * psi[t] / psi[x[i, 0]]
        expected = coefficients[0] * action[0] + coefficients[1:] @ abs(action[1:]) ** 2
        assert_close(
            plan.evaluate(log_table, jnp.asarray(z), jnp.asarray(x), chunk_size=chunk),
            expected,
            rtol=2e-12,
            atol=2e-12,
        )


def test_empty_event_list_preserves_batch_dimension_and_zero_gradient():
    x = jnp.array([[2], [0], [1]])
    plan = prepare_connections(
        levels(), x, jnp.empty((0, 1), x.dtype), jnp.empty(0), jnp.empty(0, jnp.int32)
    )
    z = jnp.zeros(3)

    def energy(z):
        return plan.evaluate(log_table, z, x, chunk_size=None).sum()

    assert energy(z) == 0
    np.testing.assert_array_equal(jax.grad(energy)(z), [0, 0, 0])
