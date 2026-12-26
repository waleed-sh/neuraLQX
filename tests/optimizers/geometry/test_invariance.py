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


"""Global phase, projective null directions, and mixed parameter coordinates."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import levels


def mixed(p, x):
    i = x[..., 0]
    return (p["a"] + 1j * jnp.imag(p["z"])) * i + p["z"] * i**2 + p["offset"]


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize(
    "method", [solver.cholesky, solver.solve(assume_a="pos"), solver.cg, solver.gmres]
)
def test_normalization_and_global_phase_are_null_and_complex_leaves_round_trip(
    build, method
):
    h = levels(3)
    params = {
        "a": jnp.array(0.3),
        "z": jnp.array(0.2 + 0.35j),
        "offset": jnp.array(0.1 - 0.7j),
    }
    state = VariationalState(
        sampler=MetropolisLocal(h, n_chains=1),
        apply_fn=mixed,
        parameters=params,
        n_samples=6,
        seed=4,
    )
    state.samples = jnp.array([[[0], [0], [1], [2], [2], [2]]])
    x = np.arange(3)
    p = np.array([2, 1, 3]) / 6
    # Flattened coordinates are a, Re(offset), Im(offset), Re(z), Im(z).
    jac = np.column_stack([x, np.ones(3), 1j * np.ones(3), x**2, 1j * (x + x**2)])
    centered = jac - p @ jac
    gram = (centered.conj().T @ (p[:, None] * centered)).real
    metric = build(state, mode="complex")
    np.testing.assert_allclose(metric.to_dense(), gram, atol=3e-6)
    for constant in [1.0, 1j]:
        delta = {
            "a": jnp.array(0.0),
            "z": jnp.array(0j),
            "offset": jnp.asarray(constant + 0j),
        }
        actual = metric @ delta
        for leaf in actual.values():
            np.testing.assert_allclose(leaf, 0.0, atol=1e-6)
    rhs = {
        "a": jnp.array(0.6),
        "offset": jnp.array(0.3 - 0.1j),
        "z": jnp.array(0.3 + 0.2j),
    }
    shifted = metric + 0.5
    y, _ = shifted.solve(method, rhs)
    assert y["a"].dtype == params["a"].dtype and y["z"].dtype == params["z"].dtype
    coords = [y["a"], y["offset"].real, y["offset"].imag, y["z"].real, y["z"].imag]
    np.testing.assert_allclose(
        (gram + 0.5 * np.eye(5)) @ coords, [0.6, 0.3, -0.1, 0.3, 0.2], atol=1e-5
    )


@pytest.mark.parametrize("build", [qgt_jacobian_dense, qgt_onthefly])
@pytest.mark.parametrize(
    "form", ["cg", "gmres", "auto", "configured-inner", "raw-matrix", "dense-operator"]
)
def test_real_krylov_coordinates_preserve_tree_preconditioner_and_warm_start(
    build, form, monkeypatch
):
    from neuralqx.optimizer import DenseLinearOperator
    from neuralqx.optimizer import QGTJacobianDense
    from neuralqx.optimizer import QGTOnTheFly
    from neuralqx.optimizer.qgt import _LinearizedQGT

    from .reference import covariance
    from .reference import pack
    from .reference import state_for
    from .reference import unpack

    state = state_for("complex")
    metric = build(state, mode="complex", diag_shift=0.4)
    gram = covariance("complex", shift=0.4)
    diag = np.diag(gram)

    def tree_precondition(v):
        z = v["w"]
        return {"w": jnp.real(z) / diag[:2] + 1j * jnp.imag(z) / diag[2:]}

    def forbidden(*args):
        pytest.fail("A matrix-free solve requested a dense QGT")

    for cls in (QGTJacobianDense, QGTOnTheFly, _LinearizedQGT):
        monkeypatch.setattr(cls, "to_dense", forbidden)
    seed = pack([0.03, -0.05, 0.07, 0.08], "complex")
    rhs = np.array([0.11, 0.34, -0.42, 0.09])
    opts = {"x0": seed, "tol": 1e-6, "maxiter": 20}
    if form == "configured-inner":
        method = solver.auto(
            dense_threshold=0, iterative_solver=solver.cg(M=tree_precondition)
        )
    elif form == "auto":
        method = solver.auto(
            dense_threshold=0, iterative_kwargs={"M": tree_precondition}
        )
    elif form in ("raw-matrix", "dense-operator"):
        m = jnp.diag(jnp.asarray(1 / diag))
        opts["M"] = m if form == "raw-matrix" else DenseLinearOperator(matrix=m)
        method = solver.cg
    else:
        method = {"cg": solver.cg, "gmres": solver.gmres}[form](M=tree_precondition)
    answer, _ = metric.solve(method, pack(rhs, "complex"), **opts)
    np.testing.assert_allclose(gram @ unpack(answer, "complex"), rhs, atol=4e-6)
