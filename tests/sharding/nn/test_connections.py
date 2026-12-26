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


"""Partitioned connected-state evaluation with repeated owners and ragged final chunks."""

import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx import nn
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.nn.reference import MODELS
from tests.nn.reference import adjacent_label_rnn
from tests.nn.reference import check_adjacent_label_connections
from tests.nn.reference import directions
from tests.nn.reference import evaluate
from tests.nn.reference import make_model
from tests.nn.reference import parameters
from tests.nn.reference import shifted

from .expectations import assert_owned
from .expectations import mode_context

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize("floating_sources", [False, True])
def test_tensor_cached_prefix_distinguishes_adjacent_integer_labels(floating_sources):
    with mode_context((True, False, True)):
        mesh = tensor_mesh()
        model = nn.init_tensor_parallel(adjacent_label_rnn)
        with jax.set_mesh(mesh):
            check_adjacent_label_connections(
                model,
                floating_sources,
                3,
                lambda x: jax.device_put(
                    x, NamedSharding(mesh, P(tuple(mesh.axis_names[:-1])))
                ),
            )


@pytest.mark.parametrize("floating_alphabet", [False, True])
def test_tensor_sampler_cannot_enter_a_rounded_alias_of_an_autoregressive_label(
    floating_alphabet,
):
    from neuralqx.hilbert import ExplicitLocalSpace
    from neuralqx.hilbert import HomogeneousDiscreteHilbert
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.vqs import VariationalState
    from tests.samplers.reference import path_graph

    floats = np.asarray([16777216, 16777220], np.float32)
    integers = np.asarray([16777217, 16777220], np.int32)
    domain, alphabet = (integers, floats) if floating_alphabet else (floats, integers)
    h = HomogeneousDiscreteHilbert(
        path_graph(1), ExplicitLocalSpace(tuple(domain.tolist()), dtype=domain.dtype)
    )
    with mode_context((True, False, True)):
        model = nn.AutoregressiveRNN(1, 4, local_states=alphabet, rngs=71)
        n = jax.device_count()
        state = VariationalState(
            MetropolisLocal(h, n_chains=n), model, n_samples=16 * n, seed=93
        )
        logs = state.log_value(jnp.asarray(domain[:, None]))
        np.testing.assert_array_equal(np.isneginf(logs.real), [True, False])
        samples, _ = state.sample()
        np.testing.assert_array_equal(
            samples, np.full(samples.shape, 16777220, dtype=domain.dtype)
        )


@pytest.mark.parametrize("kind", MODELS)
@pytest.mark.parametrize("projected,chunk", [(False, None), (True, 3)])
def test_connected_rows_and_derivatives_follow_global_source_indices(
    kind, projected, chunk
):
    with mode_context((True, True, True)):
        n = 16
        mesh = tensor_mesh()
        work = jax.device_count() // 2

        def make():
            return make_model(kind, sites=n)

        plain = make()
        p = parameters(plain)
        model = nn.init_tensor_parallel(make)
        if projected:
            model = nn.projectors.NonVacuum()(model)
        source = np.random.default_rng(42).integers(0, 2, (4 * work, n), dtype=np.int32)
        owners = (np.arange(12 * work) * 3 + 2)[::-1] % len(source)
        target = source[owners].copy()
        target[1::4, -1] ^= 1
        target[2::4, :6] ^= 1
        target[3::4, -3] ^= 1
        target[0] = 0

        def put(x):
            return jax.device_put(
                x, NamedSharding(mesh, P(tuple(mesh.axis_names[:-1])))
            )

        s, t, o = map(put, (source, target, owners))
        graph, params, state = nnx.split(model, nnx.Param, ...)
        d = directions(p, seed=12)
        plain_d = {"model": d} if projected else d
        directions_on_devices = jax.tree.map(
            lambda v, h: jax.device_put(h, v.sharding),
            nnx.to_pure_dict(params),
            plain_d,
        )
        tangent = jax.tree.map(lambda v: v, params)
        nnx.replace_by_pure_dict(tangent, directions_on_devices)

        def amplitudes(q):
            m = nnx.merge(graph, q, state)
            return jnp.exp(m.connected_log_value(s, t, o, chunk_size=chunk))

        with jax.set_mesh(mesh):
            val, deriv = jax.jit(lambda q, u: jax.jvp(amplitudes, (q,), (u,)))(
                params, tangent
            )

        def wave(step):
            r = np.exp(evaluate(kind, shifted(p, d, step), target))
            return np.where(np.any(target != 0, axis=-1), r, 0) if projected else r

        assert_owned(val, wave(0), atol=5e-6)
        assert_owned(deriv, (wave(2e-4) - wave(-2e-4)) / 4e-4, atol=2e-5, rtol=3e-4)


@pytest.mark.parametrize("alphabet", [(8, -5, 2), (0.5, -1.0, -0.5, 1.0, 0.0)])
def test_tensor_partitioned_autoregressive_sampling_preserves_arbitrary_alphabets(
    alphabet,
):
    # Direct ancestral sampling has an exact first marginal even with a
    # nonconsecutive alphabet. Check its complete joint law on two sites.
    from itertools import product

    labels = np.sort(alphabet)
    with mode_context((True, False, True)):
        m = nn.init_tensor_parallel(
            lambda: nn.AutoregressiveRNN(2, 4, local_states=alphabet, rngs=55)
        )
        points = np.asarray(list(product(labels, repeat=2)))
        q = np.exp(2 * np.asarray(jax.jit(m.__call__)(points)).real)
        draws = np.asarray(jax.jit(lambda k: m.sample(k, 8192))(jax.random.key(615)))
        assert np.isin(draws, labels).all()
        counts = np.array([np.sum(np.all(draws == p, axis=-1)) for p in points])
        np.testing.assert_allclose(q.sum(), 1, atol=3e-7)
        assert np.all(abs(counts - 8192 * q) < 6 * np.sqrt(8192 * q * (1 - q)) + 2)
