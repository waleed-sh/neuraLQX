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


"""Independent influence-function reference for the adaptive proposal exponent."""

import jax.numpy as jnp
import numpy as np

from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from .reference import cost
from .reference import inverse
from .reference import inverse_slope

BIAS = np.array([0.21, -0.31, 0.07])
FEATURE = np.array([0.13, -0.7, 0.55])
CHARGE = np.array([1.2, -0.8, 1.9])


def model(params, x):
    i = x[..., 0]
    return jnp.asarray(BIAS)[i] + params["table"][0, 0] * jnp.asarray(FEATURE)[i]


def check_adaptation(penalty, *, chains=4, width=1, read=np.asarray):
    h = levels()
    rule = ImportanceSampling(
        exponent=1.2,
        adaptive=True,
        update_every=1,
        learning_rate=0.13,
        max_change=0.2,
        min_ess_fraction=0.01,
        probes=1,
    )
    sampler = MetropolisLocal(h, n_chains=chains, importance_sampling=rule)
    params = {"table": jnp.zeros((1, width)).at[0, 0].set(0.36)}
    v = VariationalState(
        sampler, apply_fn=model, parameters=params, seed=212, n_samples=chains * 32
    )
    if width > 1:
        assert not v.parameters["table"].sharding.is_fully_replicated
    op = MatrixRows(h, jnp.asarray(np.diag(CHARGE)), hermitian=True)
    physical = cost(op) if penalty else op
    x = read(v.samples)[..., 0]
    assert len(np.unique(x)) == 3
    measure = v.sample_measure
    logs = BIAS + 0.36 * FEATURE
    np.testing.assert_allclose(
        read(measure.log_density), rule.exponent * logs[x], atol=2e-6
    )
    empirical = np.bincount(x.ravel(), minlength=3) / x.size
    ratio = np.exp((2 - rule.exponent) * logs)

    def energy_grad(frequencies):
        w = frequencies * ratio
        w /= w.sum()
        m = w @ CHARGE
        g = 2 * ((w * (CHARGE - m)) @ FEATURE)
        return (inverse(m), inverse_slope(m) * g) if penalty else (m, g)

    value, g = energy_grad(empirical)
    # Contaminate the empirical measure at each label and differentiate the
    # entire ratio gradient. One real parameter makes a single random-sign
    # probe exact after squaring, independently of the sign drawn by JAX.
    eps = 2e-5
    influence = []
    for unit in np.eye(3):
        delta = eps * (unit - empirical)
        influence.append(
            (energy_grad(empirical + delta)[1] - energy_grad(empirical - delta)[1])
            / (2 * eps)
        )
    squared = np.square(influence)
    step = (
        rule.learning_rate
        * ((empirical * (logs - empirical @ logs)) @ squared)
        / (empirical @ squared)
    )
    expected = rule.exponent + np.clip(step, -rule.max_change, rule.max_change)
    stats, grad = v.expect_and_grad(physical)
    np.testing.assert_allclose(stats.mean, value, atol=2e-6)
    expected_grad = np.zeros((1, width))
    expected_grad[0, 0] = g
    np.testing.assert_allclose(read(grad["table"]), expected_grad, atol=3e-6)
    np.testing.assert_allclose(v.sampling_exponent, expected, atol=3e-6)
    assert v.sample_measure is measure
    v.expect_and_grad(physical)
    np.testing.assert_allclose(v.sampling_exponent, expected, atol=3e-6)
    v.sample()
    np.testing.assert_allclose(v.sample_measure.exponent, expected, atol=3e-6)
    assert v.sample_measure.batch_id == measure.batch_id + 1
