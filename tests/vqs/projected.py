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


"""A projected state whose squared action has exactly one possible output per ket."""

import jax.numpy as jnp
import numpy as np

from neuralqx.jax.sharding import place_sample_batch
from neuralqx.nn.projectors import NonVacuum
from neuralqx.operator import PenaltyCost
from neuralqx.operator import ReciprocalSupport
from tests.driver.reference import physical_gradient
from tests.operators.reference import C
from tests.operators.reference import MatrixRows

from .reference import check_owned
from .reference import cost
from .reference import inverse
from .reference import mixed_log
from .reference import state_and_batch
from .reference import wave


class Swap(MatrixRows):
    def residual_output_support(self):
        return ReciprocalSupport()


def check_projected_penalties(*, importance, chains, width):
    state, (_, _, c), p, _ = state_and_batch(
        importance=importance, chains=chains, width=width, model=NonVacuum()(mixed_log)
    )
    counts = np.array([3, 1, 2] if importance else [0, 2, 3])
    labels = np.repeat(np.arange(3, dtype=np.int32), counts * chains).reshape(
        chains, -1
    )
    batch = place_sample_batch(jnp.asarray(labels[..., None]))
    if importance:
        state.set_samples(
            batch, log_density=place_sample_batch(jnp.log(counts[labels]))
        )
    else:
        state.samples = batch

    # Ket 1 is mapped entirely onto the excluded vacuum. A single output draw
    # gives its exact contribution, even when the Born sample never visits 0.
    swap = np.array([[0, 2j, 0], [-2j, 0, 0], [0, 0, 0.5]])
    action = Swap(c.hilbert, jnp.asarray(swap), hermitian=True)
    operators = (PenaltyCost(c, -0.25), cost(action.squared()))

    def energy(q):
        psi = wave(q)
        psi[0] = 0
        norm = np.vdot(psi, psi).real
        transported = swap @ psi
        return (
            inverse(np.vdot(transported, transported) / norm)
            - 0.25 * np.vdot(psi, C @ psi) / norm
        )

    expected = energy(p).real
    stats, gradient = state.expect_and_grad(operators)
    for result in (
        stats,
        state.expect(operators),
        state.local_estimators(operators).to_stats(),
    ):
        check_owned(result.mean, expected)
    dz = physical_gradient(lambda t: energy(dict(p, table=t)).real, p["table"])
    h = 2e-5
    dr = (
        energy(dict(p, field=p["field"] + h)) - energy(dict(p, field=p["field"] - h))
    ) / (2 * h)
    check_owned(gradient["table"], dz)
    check_owned(gradient["field"], dr.real)
