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


"""Exact probability leaking from three variational labels into a fourth output."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.operator import FullResidual
from neuralqx.operator import ReciprocalSupport
from neuralqx.operator import SiteSupport
from tests.driver.reference import check_owned
from tests.driver.reference import physical_gradient
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.vqs.reference import cost
from tests.vqs.reference import inverse
from tests.vqs.reference import state_and_batch
from tests.vqs.reference import wave


def check_leakage(width, *, importance, reciprocal):
    v, _, p, _ = state_and_batch(
        importance=importance, chains=jax.device_count(), width=width
    )
    h = levels(4)
    embedding = BasisEmbedding(v.hilbert, h)
    dense = np.array(
        [[0, 1j, 0, 1], [-0.7j, 2, 1, -1], [1, -0.4j, 0, 2], [1j, -0.7, 1.3, 1]]
    )
    action = MatrixRows(h, jnp.asarray(dense))
    cover = ReciprocalSupport() if reciprocal else SiteSupport(h, ((0,),))
    spec = FullResidual(
        action, embedding, part="outgoing", n_probes=None, output_proposal=cover
    )
    op = cost(spec)

    def energy(q):
        psi = wave(q)
        outside = dense[3, :3] @ psi
        return inverse(abs(outside) ** 2 / np.vdot(psi, psi).real)

    stats, grad = v.expect_and_grad(op, chunk_size=3)
    check_owned(stats.mean, energy(p), atol=9e-6)
    check_owned(v.expect(op).mean, energy(p), atol=9e-6)
    dz = physical_gradient(lambda t: energy(dict(p, table=t)), p["table"])
    check_owned(grad["table"], dz, atol=2e-5)
    df = (
        energy(dict(p, field=p["field"] + 2e-5))
        - energy(dict(p, field=p["field"] - 2e-5))
    ) / 4e-5
    check_owned(grad["field"], df, atol=2e-5)
