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


"""Dense reference objectives from physical labels, independent of operator dispatch."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.hilbert import SU2Hilbert
from neuralqx.hilbert import U1Hilbert
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.lqx import LqxQR
from neuralqx.lqx import LqxSU2
from neuralqx.lqx import LqxWCL
from neuralqx.nn.projectors import NonVacuum
from neuralqx.operator import ReciprocalSupport
from neuralqx.operator import embed_operator
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisSU2
from neuralqx.vqs import VariationalState
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.operators.prebuilt.reference import star
from tests.operators.prebuilt.su2.reference import triangle_graph
from tests.sharding.nn.expectations import assert_owned
from tests.sharding.nn.expectations import directional_derivative
from tests.sharding.nn.expectations import mode_context


def observable(kind):
    if kind == "su2":
        h = SU2Hilbert(triangle_graph(), two_j_max=3, exact=True)
        m = LqxSU2(h, flux_scale=1.3)
        rows = np.asarray(h.all_states())
        j = rows[:, 0] / 2
        W = np.asarray(abs(rows[:, None, 0] - rows[None, :, 0]) == 1, float)
        return (
            h,
            m.curvature_constraint + 0.4 * m.get_area([1]),
            np.eye(len(rows)) - 0.5 * W + np.diag(0.52 * np.sqrt(j * (j + 1))),
            rows,
        )
    if kind == "qr":
        h = U1Hilbert(star(), cutoff=1, positive_qn=True)
        m = LqxQR(h)
        rows = np.asarray(h.all_states())

        def ladder(site):
            step = np.eye(3, dtype=int)[site]
            return np.all(rows[:, None, :] + step == rows[None, :, :], axis=-1).astype(
                float
            )

        # Noncommuting terms assigned to the same vertex must interfere.
        a, b = ladder(0), ladder(1)
        m.euclidean_constraint = m.sum_constraint_terms(
            {0: m.creation(0), 1: m.annihilation(0)}
        )
        m.lorentzian_constraint = m.sum_constraint_terms({0: 1j * m.annihilation(1)})
        c = a + 1j * b.T
        return h, m.quadratic_constraint, c @ c.conj().T + a.T @ a, rows
    h = U1Hilbert(triangle_graph(), cutoff=1)
    m = LqxWCL(h)
    rows = np.asarray(h.all_states())
    forward = (rows + 2) % 3 - 1
    shift = np.all(forward[:, None, :] == rows[None, :, :], axis=-1).astype(float)
    ref = 2 * np.eye(len(rows)) - shift - shift.T
    return h, m.curvature_constraint, ref, rows


def check_observable(kind, mode, projected):
    with mode_context(mode) as parts:
        h, op, matrix, rows = observable(kind)
        if kind == "qr" and projected:
            op = embed_operator(
                op,
                BasisEmbedding(h, h),
                n_probes=None,
                output_proposal=ReciprocalSupport(),
            )
        n = jax.device_count()
        model = make_model("mlp", sites=h.size, width=max(4, parts))
        p = parameters(model)
        d = directions(p, seed=332)
        if projected:
            model = NonVacuum()(model)

        def wave(q):
            z = np.exp(evaluate("mlp", q, rows))
            if projected:
                z[np.all(rows == 0, axis=1)] = 0
            return z

        def energy(q):
            z = wave(q)
            return (np.vdot(z, matrix @ z) / np.vdot(z, z)).real

        sampler = MetropolisSU2 if kind == "su2" else MetropolisLocal
        v = VariationalState(
            sampler(
                h,
                n_chains=n,
                importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
            ),
            model,
            n_samples=n * len(rows),
            seed=423,
        )
        labels = np.stack([np.roll(np.arange(len(rows)), i * 3) for i in range(n)])
        x = place_sample_batch(jnp.asarray(rows[labels]))
        v.set_samples(x, log_density=jnp.zeros_like(x[..., 0], dtype=jnp.float32))
        options = dict(operator_streaming=mode[1], operator_streaming_chunk_size=3)
        assert_owned(jnp.exp(v.log_value(x)), wave(p)[labels], atol=5e-6)
        mean, grad = v.expect_and_grad(op, **options)
        np.testing.assert_allclose(mean.mean, energy(p), atol=6e-6, rtol=6e-5)
        np.testing.assert_allclose(
            v.expect(op, **options).mean, energy(p), atol=6e-6, rtol=6e-5
        )
        fd = (energy(shifted(p, d, 2e-4)) - energy(shifted(p, d, -2e-4))) / 4e-4
        np.testing.assert_allclose(
            directional_derivative(grad, d, projected), fd, atol=3e-5, rtol=4e-4
        )
        return v, op, energy(p)
