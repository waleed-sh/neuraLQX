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


"""Measure embedded-graph flux observables using distinct configurations on each owner."""

from itertools import permutations

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert import U1Hilbert
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.lqx import LqxSphericalBoSw
from neuralqx.lqx import LqxWCL3D
from neuralqx.lqx import LqxWCL4D
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.operators.prebuilt.reference import star
from tests.sharding.nn.expectations import assert_owned
from tests.sharding.nn.expectations import directional_derivative
from tests.sharding.nn.expectations import mode_context


def check_geometry(kind, mode):
    with mode_context(mode) as parts:
        if kind == "spherical":
            g = HalfLadderGraph(5)
            h = U1Hilbert(g, cutoff=2)
            m = LqxSphericalBoSw(h, immirzi=0.7)
            v = m.inner_vertices[0]
            op = m.spherical_Ex(v)
            radial = [g.edge_to_index(e) for e in g.edges_at(v) if e in g.edges_k]
        else:
            planar = kind == "planar"
            g = star(planar)
            h = U1Hilbert(g, cutoff=2, gauge_dimensions=3)
            m = (LqxWCL3D if planar else LqxWCL4D)(h)
            v = next(v for v in g.vertices if len(g.edges_at(v)) == 3)
            op = m.get_volume(v)
        n = jax.device_count()
        rows = np.random.default_rng(413).integers(
            -2, 3, (n, 7, h.size), dtype=np.int32
        )
        if kind == "spherical":
            assert len(radial) == 2
            values = 0.35 * rows[..., radial].sum(-1)
        else:
            flux = rows.reshape(n, 7, 3, 3).swapaxes(-2, -1)
            total = 0.0
            for edges in permutations(g.edges_at(v), 2 if planar else 3):
                q = [flux[..., g.edge_to_index(e), :] for e in edges]
                contribution = (
                    np.cross(*q)
                    if planar
                    else np.einsum("...i,...i->...", q[0], np.cross(q[1], q[2]))
                )
                total = total + g.signs[v][edges] * contribution
            values = np.linalg.norm(total, axis=-1) if planar else np.sqrt(abs(total))
        net = make_model("mlp", sites=h.size, width=max(4, parts))
        p = parameters(net)
        d = directions(p, seed=53)

        def mean(q):
            weights = np.exp(2 * evaluate("mlp", q, rows).real)
            return np.sum(weights * values) / np.sum(weights)

        state = VariationalState(
            MetropolisLocal(
                h,
                n_chains=n,
                importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
            ),
            net,
            n_samples=n * 7,
            seed=24,
        )
        x = place_sample_batch(jnp.asarray(rows))
        xp, mel = op.get_conn_padded(x.reshape(-1, h.size))
        assert_owned(xp[:, 0], rows.reshape(-1, h.size))
        assert_owned(mel[:, 0], values.ravel(), atol=5e-6)
        state.set_samples(x, log_density=jnp.zeros_like(x[..., 0], dtype=jnp.float32))
        stats, grad = state.expect_and_grad(op)
        np.testing.assert_allclose(stats.mean, mean(p), atol=6e-6, rtol=3e-5)
        expected = (mean(shifted(p, d, 2e-4)) - mean(shifted(p, d, -2e-4))) / 4e-4
        np.testing.assert_allclose(
            directional_derivative(grad, d, False), expected, atol=2e-5, rtol=5e-4
        )
