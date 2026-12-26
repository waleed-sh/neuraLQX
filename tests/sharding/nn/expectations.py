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


"""One physical reference for all combinations of sample, operator and tensor sharding."""

from contextlib import contextmanager
from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from neuralqx.hilbert import BasisEmbedding
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.operator import ReciprocalSupport
from neuralqx.operator import embed_operator
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.physics import spin_hamiltonian
from tests.nn.projections import projection_matrix
from tests.nn.projections import projector_for
from tests.nn.reference import basis
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted
from tests.samplers.reference import levels
from tests.sharding.layouts import execution

MODES = tuple(product((False, True), repeat=3))
MODE_IDS = tuple(
    "+".join(
        name
        for name, v in zip(("samples", "operators", "tensor"), mode, strict=True)
        if v
    )
    or "serial"
    for mode in MODES
)


@contextmanager
def mode_context(mode):
    samples, operators, network = mode
    n = jax.device_count()
    size = 1
    if network:
        size = 2 if samples or operators else n
        if n % size:
            pytest.skip("requires a divisible tensor group")
    with execution(samples=samples, operators=operators, tensor=size):
        yield size


def assert_owned(actual, expected, *, atol=5e-6, rtol=5e-5):
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    for shard in actual.addressable_shards:
        np.testing.assert_allclose(
            shard.data, expected[shard.index], rtol=rtol, atol=atol
        )


def global_values(array):
    if array.is_fully_addressable or array.sharding.is_fully_replicated:
        return np.asarray(array)
    from jax.experimental.multihost_utils import process_allgather

    return np.asarray(process_allgather(array, tiled=True))


def directional_derivative(grad, d, projected):
    params = nnx.to_pure_dict(grad)
    if projected:
        params = params["model"]
    return sum(
        np.vdot(global_values(g), u).real
        for g, u in zip(jax.tree.leaves(params), jax.tree.leaves(d), strict=True)
    )


def check_energy(kind, mode, projection="plain", *, streaming=False, square=False):
    with mode_context(mode) as parts:
        n = max(4, parts) if kind == "jastrow" else 4
        width = max(4, parts)
        h = levels(2, n)
        model = make_model(kind, sites=n, width=width)
        p = parameters(model)
        if projection != "plain":
            projector = projector_for(projection, n)
            model = projector(model)
        rows = basis(n)
        op, H = spin_hamiltonian(h)
        if square:
            op = op.squared()
            H = H.conj().T @ H
            if projection != "plain":
                # The default residual draws random output probes. Sum the
                # complete adjoint support for a deterministic dense comparison.
                op = embed_operator(
                    op,
                    BasisEmbedding(h, h),
                    n_probes=None,
                    output_proposal=ReciprocalSupport(),
                )
        projector = projection_matrix(rows, projection)

        def wave(params):
            return projector @ np.exp(evaluate(kind, params, rows))

        psi = wave(p)

        def energy(q):
            z = wave(q)
            return (np.vdot(z, H @ z) / np.vdot(z, z)).real

        sampler = MetropolisLocal(
            h,
            n_chains=jax.device_count(),
            importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
        )
        v = VariationalState(
            sampler, model, n_samples=len(rows) * jax.device_count(), seed=13
        )
        if parts > 1:
            sharded = [
                a
                for a in jax.tree.leaves(v.parameters)
                if not a.sharding.is_fully_replicated
            ]
            assert sharded and all(
                a.sharding.device_set == set(jax.devices()) for a in sharded
            )
        # Each partition has a different first row. The uniform proposal visits
        # the complete basis, so importance weighting gives an exact Born sum.
        indices = np.stack(
            [np.roll(np.arange(len(rows)), i * 3) for i in range(jax.device_count())]
        )
        x = place_sample_batch(jnp.asarray(rows[indices]))
        v.set_samples(x, log_density=jnp.zeros_like(x[..., 0], dtype=jnp.float32))
        assert_owned(jnp.exp(v.log_value(x)), psi[indices], atol=2e-6)
        weights = abs(psi[indices]) ** 2
        assert_owned(v.sample_weights, weights / weights.sum(), atol=4e-7)
        opts = dict(operator_streaming=streaming, operator_streaming_chunk_size=3)
        stats, grad = v.expect_and_grad(op, **opts)
        np.testing.assert_allclose(stats.mean, energy(p), rtol=5e-5, atol=5e-6)
        np.testing.assert_allclose(v.expect(op, **opts).mean, stats.mean, atol=3e-6)
        d = directions(p)
        reference = (energy(shifted(p, d, 2e-4)) - energy(shifted(p, d, -2e-4))) / 4e-4

        np.testing.assert_allclose(
            directional_derivative(grad, d, projection != "plain"),
            reference,
            atol=2e-5,
            rtol=3e-4,
        )
        if mode == (True, True, True) and projection == "plain" and not square:
            from tests.nn.reference import coordinate_gradient

            expected = coordinate_gradient(energy, p)
            for measured, ref in zip(
                jax.tree.leaves(nnx.to_pure_dict(grad)),
                jax.tree.leaves(expected),
                strict=True,
            ):
                np.testing.assert_allclose(
                    global_values(measured), ref, atol=2e-6, rtol=6e-4
                )
        return v
