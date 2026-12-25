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


"""The same real wavefunction expressed with real, complex, or mixed trainables."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from neuralqx.vqs import force_to_grad
from tests.operators.reference import A
from tests.operators.reference import C
from tests.operators.reference import matrices

pytestmark = pytest.mark.jaxjit
U = np.array([0.5, -0.4, 0.8])
V = np.array([-0.7, 0.9, 0.13])
LOG = np.log(np.sqrt([1, 2, 3]))


def real_log(p, x, *, form):
    a = p["z"].real if form != "real" else p["u"]
    b = p["z"].imag if form == "complex" else p["v"]
    i = x[..., 0]
    return jnp.asarray(LOG)[i] + a * jnp.asarray(U)[i] + b * jnp.asarray(V)[i]


@pytest.mark.parametrize("form", ["real", "complex", "mixed"])
@pytest.mark.parametrize("importance", [False, True])
def test_real_output_with_imaginary_matrix_elements_has_representation_independent_gradients(
    form, importance
):
    a, _, c = matrices()
    raw = {
        "real": {"u": 0.0, "v": 0.0},
        "complex": {"z": 0j},
        "mixed": {"z": 0j, "v": 0.0},
    }[form]
    params = jax.tree.map(jnp.asarray, raw)
    sampler = MetropolisLocal(
        c.hilbert,
        n_chains=1,
        importance_sampling=ImportanceSampling(adaptive=False) if importance else None,
    )
    v = VariationalState(
        sampler,
        apply_fn=partial(real_log, form=form),
        parameters=params,
        seed=12,
        n_samples=6,
    )
    counts = np.array([3, 1, 2] if importance else [1, 2, 3])
    x = jnp.asarray(np.repeat(np.arange(3, dtype=np.int32), counts)[None, :, None])
    if importance:
        v.set_samples(x, log_density=jnp.log(jnp.asarray(counts)[x[..., 0]]))
    else:
        v.samples = x

    def objective(t, s, m):
        psi = np.exp(LOG + t * U + s * V)
        return np.vdot(psi, m @ psi) / np.vdot(psi, psi)

    for op, m in ((a, A), (c, C)):
        measured, g = v.expect_and_grad(op)
        np.testing.assert_allclose(measured.mean, objective(0, 0, m), atol=2e-6)
        dx = (objective(2e-5, 0, m) - objective(-2e-5, 0, m)) / 4e-5
        dy = (objective(0, 2e-5, m) - objective(0, -2e-5, m)) / 4e-5
        physical = {
            "real": {"u": dx, "v": dy},
            "complex": {"z": dx + 1j * dy},
            "mixed": {"z": dx, "v": dy},
        }[form]
        for k in physical:
            np.testing.assert_allclose(g[k], physical[k], atol=3e-6)
    _, forces = v.expect_and_forces(c)
    psi = np.exp(LOG)
    centered = psi * (C @ psi) / np.dot(psi, psi) - psi**2 / np.dot(
        psi, psi
    ) * objective(0, 0, C)
    fu, fv = U @ centered, V @ centered
    expected = {
        "real": {"u": fu, "v": fv},
        "complex": {"z": fu.real + 1j * fv.real},
        "mixed": {"z": fu.real, "v": fv},
    }[form]
    for k in expected:
        np.testing.assert_allclose(forces[k], expected[k], atol=3e-6)


@pytest.mark.parametrize("chunk", [None, 5])
@pytest.mark.parametrize("sequence", [False, True])
def test_direct_covariance_update_matches_full_complex_forces(chunk, sequence):
    from .reference import state_and_batch

    state, (_, _, c), _, _ = state_and_batch(chains=2)
    op = (c, c) if sequence else c
    batch = np.asarray(state.samples)[:, ::-1].copy()
    options = dict(chunk_size=chunk, samples=batch)
    reference, forces = state.expect_and_forces(op, **options)
    expected = force_to_grad(forces, state.parameters, machine_pow=state.machine_pow)
    stats, gradient = state.expect_and_grad(op, **options)
    assert abs(forces["field"].imag) > 1e-4
    for name in ("mean", "variance", "error_of_mean"):
        np.testing.assert_allclose(
            getattr(stats, name), getattr(reference, name), atol=2e-6
        )
    for key in expected:
        assert gradient[key].dtype == state.parameters[key].dtype
        np.testing.assert_allclose(gradient[key], expected[key], rtol=2e-6, atol=2e-6)


def test_covariance_pullback_preserves_the_zero_tangent_of_an_integer_lookup_table():
    from .reference import FEATURES
    from .reference import mixed_log
    from .reference import state_and_batch
    from .reference import wave

    original, (_, _, c), p, _ = state_and_batch()

    def relabeled(params, x):
        return mixed_log(params, params["labels"][x])

    state = VariationalState(
        original.sampler,
        apply_fn=relabeled,
        seed=13,
        parameters={**original.parameters, "labels": jnp.arange(3, dtype=jnp.int32)},
    )
    state.samples = original.samples
    _, force = state.expect_and_forces(c)
    psi = wave(p)
    mean = np.vdot(psi, C @ psi) / np.vdot(psi, psi)
    residual = psi.conj() * (C @ psi - mean * psi) / np.vdot(psi, psi)
    np.testing.assert_allclose(force["field"], np.vdot(FEATURES, residual), atol=2e-6)
    assert force["labels"].dtype == jax.dtypes.float0
