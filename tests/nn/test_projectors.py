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


"""Projection in amplitude space with exact nodes, signs and interference."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import linen

import jax
from neuralqx import nn
from neuralqx.nn import projectors as pr
from neuralqx.nn.projectors.utils import coherent_logsum

from .projections import Reversal
from .projections import projection_matrix
from .projections import projector_for
from .reference import basis


@pytest.mark.parametrize("kind", ["nonvacuum", "even", "odd", "phase", "selected"])
@pytest.mark.parametrize("chunk", [None, 1, 5])
@pytest.mark.jaxjit
def test_projection_and_connected_rows_implement_the_same_hermitian_idempotent(
    kind, chunk
):
    rows = basis(3)
    p = jnp.array([0.21 + 0.3j, -0.17 + 0.8j, 0.6 - 0.31j])

    def model(x):
        return x @ p

    projector = projector_for(kind, rows.shape[-1], chunk)
    mat = projection_matrix(rows, kind)
    np.testing.assert_allclose(mat @ mat, mat, atol=1e-15)
    np.testing.assert_allclose(mat.T.conj(), mat, atol=1e-15)
    psi = np.exp(np.asarray(rows) @ np.asarray(p))
    target = mat @ psi
    out = jax.jit(lambda x: projector.project(model, x))(rows.reshape(2, 4, 3))
    np.testing.assert_allclose(np.exp(out).ravel(), target, rtol=3e-6, atol=5e-7)
    np.testing.assert_array_equal(np.isneginf(np.real(out)).ravel(), target == 0)
    order = np.array([5, 1, 5, 0, 7, 3])
    owners = jnp.array([0, 2, 1, 0, 2, 1])

    def connected(s, t, o, chunk_size=None):
        return model(t)

    v = projector.project_connected(
        model,
        connected,
        jnp.asarray(rows[:3]),
        jnp.asarray(rows[order]),
        owners,
        chunk_size=chunk,
    )
    np.testing.assert_allclose(np.exp(v), target[order], atol=5e-7)
    twice = projector.project(lambda x: projector.project(model, x), jnp.asarray(rows))
    np.testing.assert_allclose(np.exp(twice), target, atol=8e-7)


@pytest.mark.parametrize(
    "base", ["nnx", "linen", "callable", "decorated-nnx", "decorated-linen"]
)
@pytest.mark.parametrize("row", [True, False])
def test_wrapped_model_preserves_parameters_and_projected_amplitudes(base, row):
    states = jnp.asarray(basis(3))
    projection = Reversal() if row else pr.NonVacuum(vacuum=(0, 0, 0))
    if base == "callable":

        def fn(p, x):
            return x @ p

        p = jnp.array([0.1 + 0.2j, 0.3 + 0.1j, -0.2j])
        plain, projected = fn(p, states), projection(fn)(p, states)
    elif "linen" in base:
        if base == "decorated-linen":
            wrapped = nn.to_linen(projection(nn.MLP), 3, (4,))
        else:
            wrapped = projection(nn.models.linen.MLP(3, (4,)))
        key = jax.random.key(12)
        variables = wrapped.init(key, states)
        raw = wrapped.model
        p = variables["params"]["model"]
        plain = raw.apply({"params": p}, states)
        projected = wrapped.apply(variables, states)
        connected = wrapped.apply(
            variables,
            states[:2],
            states,
            jnp.arange(8) % 2,
            chunk_size=3,
            method=wrapped.connected_log_value,
        )
        np.testing.assert_allclose(np.exp(connected), np.exp(projected), atol=1e-6)
    else:
        raw = nn.MLP(3, (4,), rngs=8)
        wrapped = (
            projection(nn.MLP)(3, (4,), rngs=8)
            if base == "decorated-nnx"
            else projection(raw)
        )
        plain, projected = raw(states), wrapped(states)
        connected = wrapped.connected_log_value(
            states[:2], states, jnp.arange(8) % 2, chunk_size=3
        )
        np.testing.assert_allclose(np.exp(connected), np.exp(projected), atol=1e-6)
    mat = projection_matrix(np.asarray(states), "even" if row else "nonvacuum")
    np.testing.assert_allclose(np.exp(projected), mat @ np.exp(plain), atol=1e-6)


def test_log_domain_coherent_sum_survives_extreme_magnitudes_and_exact_nodes():
    logs = jnp.array(
        [
            [900 + 0.2j, 900 + 0.2j, -np.inf],
            [-900 + 0.3j, -901 - 0.2j, -np.inf],
            [2.0, 2.0, -np.inf],
        ]
    )
    c = jnp.array([[2, -1, 0], [1, 0.5j, 0], [1, -1, 0]])
    actual = jax.jit(coherent_logsum)(logs, c)
    np.testing.assert_allclose(
        actual[:2],
        [900 + 0.2j, -900 + np.log(np.exp(0.3j) + 0.5j * np.exp(-1 - 0.2j))],
        atol=6e-5,
    )
    assert np.isneginf(actual[-1].real) and not np.isnan(actual[-1].imag)
    np.testing.assert_allclose(
        jax.grad(lambda k: coherent_logsum(logs[:1] + k, c[:1]).real.sum())(0.0),
        1,
        atol=2e-6,
    )


def test_custom_projector_registry_preserves_identity_and_refuses_ambiguous_names(
    monkeypatch,
):
    from neuralqx.nn.projectors import registry

    monkeypatch.setattr(registry, "_REGISTRY", dict(registry._REGISTRY))

    class TestChargeZero(pr.DiagonalProjector):
        def keep(self, states):
            return states.sum(-1) == 0

    assert isinstance(pr.get_projector("test_charge_zero"), TestChargeZero)
    assert isinstance(
        pr.test_charge_zero(), TestChargeZero
    ) and "test_charge_zero" in dir(pr)
    for name in ("_private", "class", "Projector", "with space"):
        with pytest.raises(ValueError):
            pr.register_projector(TestChargeZero, name=name)
    with pytest.raises(ValueError):
        pr.register_projector(Reversal, name="nonvacuum")
    assert (
        pr.register_projector(name="nonvacuum", replace=True)(TestChargeZero)
        is TestChargeZero
    )
    with pytest.raises(KeyError):
        pr.get_projector("unknown")
    with pytest.raises(AttributeError):
        _ = pr.unknown
    for invalid in (pr.Projector, object):
        with pytest.raises(TypeError):
            pr.register_projector(invalid)
    with pytest.raises(TypeError):
        pr.NonVacuum()(object())


@pytest.mark.parametrize("bad", [0, -1, True, 0.5])
def test_chunk_and_vacuum_contracts(bad):
    with pytest.raises(ValueError):
        Reversal(evaluation_chunk_size=bad)
    with pytest.raises(ValueError):
        pr.NonVacuum(vacuum=(0, 1)).keep(jnp.zeros((4, 3)))


def test_linen_row_projection_can_initialize_through_connected_entrypoint():
    class Bare(linen.Module):
        @linen.compact
        def __call__(self, x):
            return linen.Dense(1)(x.astype(jnp.float32))[..., 0]

    wrapped = Reversal()(Bare())
    rows = jnp.asarray(basis(2))
    args = (rows[:2], rows, jnp.arange(4) % 2)
    variables = wrapped.init(
        jax.random.key(9), *args, method=wrapped.connected_log_value
    )
    np.testing.assert_allclose(
        wrapped.apply(variables, *args, method=wrapped.connected_log_value),
        wrapped.apply(variables, rows),
        atol=1e-6,
    )
