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


"""Linear systems distributed by rows, columns or replicas on reordered meshes."""

import numpy as np
import pytest

import jax
from neuralqx.optimizer import solver
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("method", ["solve", "cholesky", "pinv", "cg", "gmres"])
@pytest.mark.parametrize("layout", ["rows", "columns", "replicated"])
@pytest.mark.parametrize("reverse,compiled", [(False, False), (True, True)])
def test_residual_and_solution_match_global_complex_system(
    method, layout, reverse, compiled
):
    n = 2 * jax.device_count()
    rng = np.random.default_rng(16)
    raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    matrix = 2 * np.eye(n) + raw.conj().T @ raw / n
    if method == "gmres":
        matrix += np.triu(raw, 1) / n
    truth = np.arange(n) / n + 1j * np.linspace(0.6, -0.4, n)
    rhs = matrix @ truth
    mesh = work_mesh(reverse)
    axes = {"rows": ("chains", None), "columns": (None, "chains"), "replicated": ()}[
        layout
    ]
    a = place(matrix, mesh, *axes)
    b = place(rhs, mesh)

    def solve(op, target):
        fn = getattr(solver, method)
        kwargs = dict(tol=1e-6, maxiter=4 * n) if method in ("cg", "gmres") else {}
        return fn(op, target, **kwargs)[0]

    with jax.set_mesh(mesh):
        x = (jax.jit(solve) if compiled else solve)(a, b)
    np.testing.assert_allclose(x, truth, atol=9e-6, rtol=1e-5)
    np.testing.assert_allclose(matrix @ np.asarray(x), rhs, atol=2e-5)
    assert x.sharding.device_set == a.sharding.device_set


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("smooth", [False, True])
def test_distributed_spectral_filter_discards_only_known_null_modes(smooth, reverse):
    n = 2 * jax.device_count()
    u, _ = np.linalg.qr(np.random.default_rng(18).normal(size=(n, n)))
    eig = np.linspace(0.5, 2, n)
    eig[:2] = [0, 0.01]
    matrix = (u * eig) @ u.T
    b = np.linspace(-1, 1, n)
    mesh = work_mesh(reverse)
    a = place(matrix, mesh, "chains", None)
    op = solver.pinv_smooth if smooth else solver.pinv
    kw = dict(rtol=0.06, rtol_smooth=0.0) if smooth else dict(rtol=0.06)
    result, info = op(a, place(b, mesh), **kw)
    good = eig > 0.06 * eig.max()
    projected = u[:, good] @ (u[:, good].T @ b)
    np.testing.assert_allclose(matrix @ np.asarray(result), projected, atol=8e-6)
    if smooth:
        assert int(info["rank"]) == sum(good)
