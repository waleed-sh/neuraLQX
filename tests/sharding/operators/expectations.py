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


"""Exact complex actions and Wirtinger-coordinate gradients for partitioned expectations."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.tensor_parallel import network_sharding_enabled
from neuralqx.operator import SumOfSquares
from neuralqx.operator import VertexSum
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import matrices
from tests.operators.wrappers.test_expectations import finite_gradient
from tests.operators.wrappers.test_expectations import quotient


def log_amplitude(parameters, states):
    table = parameters["z"] @ jnp.asarray([0.25, 0.75])
    return table[states[..., 0].astype(jnp.int32)]


def distributed_expectation(kind, streaming):
    a, b, c = matrices()
    counts = np.array([1, 2, 5])
    z = 0.5 * np.log(counts) + 1j * np.array([0.3, -0.5, 0.7])
    psi = np.exp(z)
    n = jax.device_count()
    # Contiguous shards deliberately have different empirical means.
    labels = np.repeat(np.arange(3, dtype=np.int32), n * counts).reshape(n, -1)
    state = VariationalState(
        sampler=MetropolisLocal(a.hilbert, n_chains=n),
        apply_fn=log_amplitude,
        parameters={"z": jnp.asarray(np.repeat(z[:, None], 2, axis=1))},
        n_samples=labels.size,
        seed=12,
    )
    if network_sharding_enabled():
        assert not state.parameters["z"].sharding.is_fully_replicated
    state.samples = place_sample_batch(jnp.asarray(labels[..., None]))
    if kind == "linear":
        op = VertexSum(
            (c, a, a.adjoint, b, b.adjoint),
            coefficients=(0.5, 1j, -1j, -0.7, -0.7),
            vertices=tuple(range(5)),
        )
        mat = 0.5 * C + 1j * (A - A.conj().T) - 0.7 * (B + B.conj().T)
        local = mat @ psi / psi
    elif kind == "coherent-square":
        op = (a + 0.75j * b).squared()
        h = A + 0.75j * B
        mat = h.conj().T @ h
        local = abs(h @ psi / psi) ** 2
    elif kind == "independent-squares":
        op = SumOfSquares((a, b, c))
        mat = sum(h.conj().T @ h for h in (A, B, C))
        local = sum(abs(h @ psi / psi) ** 2 for h in (A, B, C))
    elif kind == "destructive":
        op = (a - a).squared()
        mat = np.zeros_like(A)
        local = np.zeros(3)
    else:
        op = a.adjoint @ a
        mat = A.conj().T @ A
        local = mat @ psi / psi
    opts = dict(operator_streaming=streaming, operator_streaming_chunk_size=2)
    values = state.local_estimators(op, **opts).data
    for shard in values.addressable_shards:
        np.testing.assert_allclose(
            shard.data, local[labels][shard.index], atol=8e-6, rtol=4e-6
        )

    def energy(x):
        return quotient(mat, np.exp(x)).real

    stats, grad = state.expect_and_grad(op, **opts)
    np.testing.assert_allclose(stats.mean, energy(z), atol=1.5e-5, rtol=5e-6)
    np.testing.assert_allclose(
        grad["z"],
        finite_gradient(energy, z)[:, None] * np.array([0.25, 0.75]),
        atol=2e-5,
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        state.expect(op, **opts).mean, energy(z), atol=1.5e-5, rtol=5e-6
    )
    return state.samples, stats.mean
