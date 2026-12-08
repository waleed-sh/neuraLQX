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


"""Known nonsymmetric systems for checking global GMRES updates and derivatives."""

import jax.numpy as jnp
import numpy as np

import jax
from jax.sharding import NamedSharding
from neuralqx.optimizer import solver
from neuralqx.optimizer.linear_operator import DenseLinearOperator


def distributed_array(values, mesh, spec):
    return jax.make_array_from_callback(
        values.shape,
        NamedSharding(mesh, spec),
        lambda index: values[index],
        dtype=values.dtype,
    )


def gmres_system(mesh, matrix_spec, vector_spec):
    n = 2 * mesh.size
    dtype = np.complex128 if jax.config.x64_enabled else np.complex64
    a = (
        np.diag(np.linspace(2.4, 4.0, n))
        + (0.3 + 0.4j) * np.eye(n, k=1)
        - 0.1j * np.eye(n, k=-1)
    ).astype(dtype)
    x = (np.cos(np.arange(n)) + 1j * np.linspace(-0.4, 0.7, n)).astype(dtype)
    op = distributed_array(a, mesh, matrix_spec)
    rhs = distributed_array(a @ x, mesh, vector_spec)
    initial = distributed_array(0.2 * x, mesh, vector_spec)
    diagonal = distributed_array(1 / np.diag(a), mesh, vector_spec)
    return a, x, op, rhs, initial, diagonal


class Matmul:
    def __init__(self, matrix):
        self.matrix, self.shape = matrix, matrix.shape

    def __matmul__(self, vector):
        return self.matrix @ vector


def check_gmres(mesh, matrix_spec, vector_spec, method, form):
    _, truth, a, b, x0, inverse = gmres_system(mesh, matrix_spec, vector_spec)
    operands = {
        "array": a,
        "operator": DenseLinearOperator(matrix=a),
        "partial": jax.tree_util.Partial(jnp.matmul, a),
        "mixed-partial": jax.tree_util.Partial(
            lambda scale, x: scale * (a @ x), jnp.ones(())
        ),
        "callable": lambda x: a @ x,
        "protocol": Matmul(a),
    }
    m = jax.tree_util.Partial(jnp.multiply, inverse)
    if form == "callable":

        def m(x):
            return inverse * x

    elif form == "mixed-partial":
        m = jax.tree_util.Partial(lambda scale, x: scale * inverse * x, jnp.ones(()))

    with jax.set_mesh(mesh):
        x, info = solver.gmres(
            operands[form],
            b,
            x0=x0,
            M=m,
            tol=2e-7,
            maxiter=12,
            restart=3,
            solve_method=method,
        )
        residual = jnp.linalg.norm(a @ x - b)
    assert info["method"] == "gmres" and int(info["info"]) == 0
    assert float(residual) < 3e-5, float(residual)
    for shard in x.addressable_shards:
        np.testing.assert_allclose(shard.data, truth[shard.index], rtol=9e-6, atol=5e-6)
    return x


def check_linear_response(mesh, matrix_spec, vector_spec):
    mat, truth, a, b, _, _ = gmres_system(mesh, matrix_spec, vector_spec)
    n = len(mat)
    dm = (0.13j * np.eye(n, k=1) - 0.2 * np.eye(n)).astype(mat.dtype)
    db = np.linspace(-0.5, 0.4, n).astype(mat.dtype)
    probe = (db + 0.5j * db[::-1]).astype(mat.dtype)
    da = distributed_array(dm, mesh, matrix_spec)
    drhs = distributed_array(db, mesh, vector_spec)
    cotangent = distributed_array(probe, mesh, vector_spec)

    def solve(matrix, rhs):
        return solver.gmres(matrix, rhs, tol=2e-7, maxiter=16, restart=4)[0]

    def observable(matrix, rhs, weights):
        return jnp.vdot(weights, solve(matrix, rhs)).real

    with jax.set_mesh(mesh):
        x, dx = jax.jit(lambda m, r, u, v: jax.jvp(solve, (m, r), (u, v)))(
            a, b, da, drhs
        )
        grad_a, grad_b = jax.jit(jax.grad(observable, argnums=(0, 1)))(a, b, cotangent)
    # A dx = db - dA x. Reverse mode solves the complex adjoint system, and
    # JAX returns the conjugate of the Euclidean gradient of a real scalar.
    adjoint = np.linalg.solve(mat.conj().T, probe).conj()
    references = (
        truth,
        np.linalg.solve(mat, db - dm @ truth),
        -np.outer(adjoint, truth),
        adjoint,
    )
    for array, expected in zip((x, dx, grad_a, grad_b), references, strict=True):
        for shard in array.addressable_shards:
            np.testing.assert_allclose(
                shard.data, expected[shard.index], atol=6e-6, rtol=8e-6
            )
