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


"""Reconstruct a live stochastic update from the exact configurations on every rank."""

import numpy as np

import jax
from tests.driver.reference import LOGS
from tests.driver.reference import check_owned
from tests.driver.reference import make_driver
from tests.driver.reference import physical_gradient
from tests.sharding.nn.expectations import global_values


def check_live_step(width):
    driver, states, matrix = make_driver(
        (0, 1), 0.75, chains=jax.device_count() * 2, width=width, importance=False
    )
    captured = []

    def observe(state, gradient, *, step, samples):
        assert state is states[len(captured)] and step == 0
        captured.append(samples)
        return gradient

    driver.preconditioner = observe
    (record,) = driver.run(1)
    assert driver.step_count == 1
    x, y = [global_values(batch)[..., 0].ravel() for batch in captured]
    assert x.size == y.size and not np.array_equal(x, y)
    z = LOGS[:2]
    density = np.exp(2 * (z[0, x].real + z[1, y].real))

    def overlap(rows):
        a, b = np.exp(rows)
        numerator = (a[x].conj() * b[x] * b[y].conj() * a[y]).real / density
        denominator = abs(a[x]) ** 2 * abs(b[y]) ** 2 / density
        return numerator.sum() / denominator.sum()

    np.testing.assert_allclose(record["orthogonality/0_1"].mean, overlap(z), atol=3e-6)
    gradient = 0.75 * physical_gradient(overlap, z)
    for i, labels in enumerate((x, y)):
        psi = np.exp(z[i])
        local = matrix @ psi / psi
        mean = local[labels].mean()
        frequencies = np.bincount(labels, minlength=3) / len(labels)
        gradient[i] += 2 * frequencies * (local - mean)
        np.testing.assert_allclose(
            record[f"Constraint/state_{i}"].mean, mean, atol=5e-6
        )
        ref = np.broadcast_to((z[i] / width - 0.02 * gradient[i])[:, None], (3, width))
        check_owned(states[i].parameters["table"], ref)
