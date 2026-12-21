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


"""Check a globally centered QGT and a replicated natural gradient across ranks."""

from tests.sharding.cluster import run_worker


def check_rank_owned_linear_systems():
    import jax.numpy as jnp
    import numpy as np

    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from neuralqx.optimizer import solver
    from tests.sharding.layouts import work_mesh

    from .gmres import check_gmres

    mesh = work_mesh()
    n = 2 * jax.device_count()
    local = n // jax.process_count()
    ix = slice(local * jax.process_index(), local * (jax.process_index() + 1))
    edge = np.diag(np.full(n - 1, 0.2 + 0.3j), 1)
    hermitian = np.diag(np.linspace(2, 4, n)) + edge + edge.conj().T
    truth = np.sin(np.arange(n)) + 1j * np.linspace(-0.4, 0.8, n)
    for solve in (solver.solve, solver.cholesky, solver.cg, solver.gmres):
        matrix = hermitian + (2 * edge if solve is solver.gmres else 0)
        # Only the owning rank supplies these coefficients and right-hand sides.
        a = jax.make_array_from_process_local_data(
            NamedSharding(mesh, P("chains", None)), matrix[ix]
        )
        rhs = jax.make_array_from_process_local_data(
            NamedSharding(mesh, P("chains")), (matrix @ truth)[ix]
        )
        assert not a.is_fully_addressable and not rhs.is_fully_addressable
        opts = (
            dict(tol=1e-6, maxiter=4 * n) if solve in (solver.cg, solver.gmres) else {}
        )
        with jax.set_mesh(mesh):
            x, _ = solve(a, rhs, **opts)
            residual = jnp.linalg.norm(a @ x - rhs)
        for shard in x.addressable_shards:
            np.testing.assert_allclose(
                shard.data, truth[shard.index], rtol=1e-5, atol=6e-6
            )
        np.testing.assert_allclose(residual, 0.0, atol=1.5e-5)
    for form in (
        "array",
        "operator",
        "partial",
        "mixed-partial",
        "callable",
        "protocol",
    ):
        for method in ("incremental", "batched"):
            check_gmres(mesh, P("chains", None), P("chains"), method, form)


def check():
    import numpy as np
    from jax.experimental import multihost_utils

    import jax
    from jax.sharding import PartitionSpec as P
    from neuralqx.optimizer import qgt_jacobian_dense
    from neuralqx.optimizer import qgt_onthefly
    from neuralqx.optimizer import solver
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh
    from tests.sharding.test_numerical_kernels import check_lag_kernels
    from tests.sharding.test_numerical_kernels import check_precision_target

    from .geometry import geometry_case
    from .gmres import check_gmres
    from .gmres import check_linear_response
    from .natural_gradient import check_energy_step
    from .sampled_step import check_sampled_steps

    if jax.local_device_count() > 2:
        with process_boundary_mesh() as mesh:
            for method in ("incremental", "batched"):
                check_gmres(
                    mesh,
                    P(("samples", "operators"), "tensor"),
                    P("tensor"),
                    method,
                    "mixed-partial",
                )
            check_linear_response(
                mesh, P(("samples", "operators"), "tensor"), P("tensor")
            )
            check_energy_step(qgt_onthefly, solver.gmres, 2)
            check_energy_step(qgt_onthefly, solver.cg, 2, scale=0.2)
        return

    with execution():
        check_lag_kernels()
        check_precision_target()
        check_rank_owned_linear_systems()
        for build in (qgt_jacobian_dense, qgt_onthefly):
            for mode in ("real", "complex", "holomorphic"):
                samples = geometry_case(build, mode, "empty-partition", None, "cg")
                assert not samples.is_fully_addressable
            geometry_case(build, "complex", "empty-partition", None, "gmres")
            geometry_case(build, "complex", "empty-partition", 4, "cg", scale=0.23)
            geometry_case(build, "holomorphic", "uniform", 4, "smooth", scale=0.15)
        owned = np.asarray(
            [s.index[0].start or 0 for s in samples.addressable_shards], dtype=np.int32
        )
        starts = np.asarray(multihost_utils.process_allgather(owned)).ravel()
        np.testing.assert_array_equal(
            np.sort(starts), 2 * np.arange(jax.device_count())
        )
        check_sampled_steps(1)

    if jax.local_device_count() == 2:
        with execution(tensor=2):
            check_energy_step(qgt_onthefly, solver.cg, 2)
            check_energy_step(qgt_onthefly, solver.gmres, 2)
            check_sampled_steps(2)


if __name__ == "__main__":
    run_worker(check)
