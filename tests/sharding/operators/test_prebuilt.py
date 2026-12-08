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


"""Partitioned physical stencils at boundaries, including streamed and adjoint actions."""

import numpy as np
import pytest

import jax
from neuralqx.graph import Graph
from neuralqx.graph import HalfLadderGraph
from neuralqx.hilbert import U1Hilbert
from neuralqx.operator.prebuilt import bojowald_swiderski as bs
from neuralqx.operator.prebuilt import qr
from neuralqx.operator.prebuilt import wcl
from tests.operators.prebuilt.bojowald_swiderski.test_difference_equation import (
    spherical_reference,
)
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("adjoint", [False, True])
@pytest.mark.parametrize("family", ["radial", "bounded-qr", "cyclic-u1", "gauss"])
@pytest.mark.installed_wheel
def test_physical_stencil_and_its_boundary_contributions_on_each_shard(
    family, adjoint, stream
):
    n = jax.device_count()
    if family == "radial":
        g = HalfLadderGraph(5)
        h = U1Hilbert(g, cutoff=3)
        base = bs.BojowaldSwiderskiVertexConstraintOperator(
            h, g.vertices_k[2], delta=2, immirzi=0.7, include_gamma_terms=False
        )
        op = base.adjoint if adjoint else base
        rows = np.random.default_rng(42).integers(-3, 4, (3 * n, h.size))
        reference = [spherical_reference(op, x) for x in rows]
        expected_x, expected_w = (
            np.stack(parts) for parts in zip(*reference, strict=True)
        )
    else:
        a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
        g = Graph([(a, b), (c, b), (c, a)], is_planar=True)
        h = U1Hilbert(
            g,
            cutoff=2,
            step=0.5,
            gauge_dimensions=2,
            positive_qn=family == "bounded-qr",
        )
        rows = 0.5 * np.random.default_rng(433).integers(
            0 if family == "bounded-qr" else -4, 5, (6 * n, h.size)
        )
        rows[0] = h.q_min
        rows[-1] = h.q_max
        if family == "bounded-qr":
            base = qr.QRCreationOperator(h, site=0, n=2)
            op = base.adjoint if adjoint else base
            expected_x = rows[:, None, :].copy()
            expected_x[:, 0, 0] += -1 if adjoint else 1
            expected_w = (
                (expected_x[:, :, 0] >= h.q_min) & (expected_x[:, :, 0] <= h.q_max)
            ).astype(float)
        elif family == "cyclic-u1":
            base = wcl.U1HolonomyOperator(h, 1, copy=1)
            op = base.adjoint if adjoint else base
            expected_x = rows[:, None, :].copy()
            i = 4
            ticks = (rows[:, i] - h.q_min) / h.q_step
            expected_x[:, 0, i] = h.q_min + h.q_step * (
                (ticks + (-1 if adjoint else 1)) % h.local_size
            )
            expected_w = np.ones((len(rows), 1))
        else:
            base = wcl.GaussConstraintOperator(h, modular=adjoint)
            op = base.adjoint if adjoint else base
            incidence = np.array([[-1, 0, 1], [1, 1, 0], [0, -1, -1]])
            div = rows.reshape(-1, 2, 3) @ incidence.T
            if adjoint:
                div = (div + 2) % 4.5 - 2
            expected_x, expected_w = (
                rows[:, None, :],
                np.sum(div**2, axis=(1, 2))[:, None],
            )
    mesh = work_mesh()
    with execution(operators=True):
        x = place(rows.astype(h.dtype), mesh, "chains", None)
        targets, weights = op.get_conn_padded(x, use_streaming=stream, chunk_size=5)
        check_slices(weights, expected_w, partitions=n, atol=2e-6, rtol=1e-6)
        for t, w in zip(
            targets.addressable_shards, weights.addressable_shards, strict=True
        ):
            # Zero-amplitude padding may use any valid source placeholder.
            active = np.asarray(w.data) != 0
            wanted = expected_x[t.index]
            np.testing.assert_array_equal(np.asarray(t.data)[active], wanted[active])
