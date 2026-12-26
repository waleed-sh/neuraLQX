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


"""GMRES on sample, operator and tensor meshes, including reusable solves and implicit AD."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import PartitionSpec as P
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.optimizer import solver
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group
from tests.sharding.layouts import work_mesh

from .gmres import check_gmres
from .gmres import check_linear_response
from .gmres import gmres_system

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("method", ["incremental", "batched"])
@pytest.mark.parametrize(
    "kind", ["samples", "operators", "tensor", "sample-tensor", "operator-tensor"]
)
def test_warm_preconditioned_gmres_on_work_and_tensor_layouts(kind, method):
    n = jax.device_count()
    if "-" in kind:
        needs_tensor_group()
    tensor = n if kind == "tensor" else (2 if "-" in kind else 1)
    if tensor == 1:
        mesh = work_mesh(reverse=kind == "operators")
        matrix_spec = P("chains", None) if kind == "samples" else P(None, "chains")
        check_gmres(mesh, matrix_spec, P("chains"), method, "array")
        return
    with execution(
        samples=kind == "sample-tensor",
        operators=kind == "operator-tensor",
        tensor=tensor,
    ):
        mesh = tensor_mesh()
        axis = {
            "sample-tensor": "samples",
            "operator-tensor": "operators",
            "tensor": None,
        }[kind]
        check_gmres(mesh, P(axis, "tensor"), P("tensor"), method, "partial")


@pytest.mark.parametrize("method", ["incremental", "batched"])
def test_all_three_axes_solve_one_global_nonsymmetric_system(method):
    n = jax.device_count()
    if n < 8 or n % 4:
        pytest.skip("requires at least two partitions on each of three axes")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 4,
        mesh_operator_axis_size=2,
    ):
        mesh = tensor_mesh()
        assert tuple(mesh.devices.shape) == (n // 4, 2, 2)
        check_gmres(
            mesh, P(("samples", "operators"), "tensor"), P("tensor"), method, "operator"
        )


def test_repeated_rhs_and_changing_operator_values_reuse_the_compiled_matvec():
    mesh = work_mesh()
    _, truth, a, b, x0, inv = gmres_system(mesh, P("chains", None), P("chains"))
    traces = []

    def multiply(matrix, vec):
        traces.append(matrix.shape)
        return matrix @ vec

    with jax.set_mesh(mesh):

        def run(scale, limit, tol):
            op = jax.tree_util.Partial(multiply, scale * a)
            x, _ = solver.gmres(
                op,
                b,
                x0=x0,
                M=jax.tree_util.Partial(jnp.multiply, inv),
                tol=tol,
                maxiter=limit,
                restart=3,
            )
            np.testing.assert_allclose(x, truth / scale, atol=8e-6)

        run(1.0, 12, 2e-6)
        compiled = len(traces)
        assert compiled > 0
        run(1.7, 14, 1e-6)
        assert len(traces) == compiled


@pytest.mark.installed_wheel
def test_gmres_implicit_derivatives_solve_the_global_tangent_and_adjoint_equations():
    check_linear_response(work_mesh(reverse=True), P("chains", None), P("chains"))
