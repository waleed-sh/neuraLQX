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


"""Exercise estimator rows on separate sample, operator and tensor workers."""

import itertools

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from tests.operators.symbolic.reference import spin_space
from tests.operators.symbolic.test_physics import hamiltonian
from tests.operators.symbolic.test_physics import independent_matrix
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh
from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def _problem(mesh):
    h = hamiltonian(spin_space(0.5, 4), "ising").compile(deduplicate_connected_components=False)
    states = np.array(list(itertools.product((-1, 1), repeat=4)), dtype=np.int32)
    axis = mesh.axis_names[0]
    # Each worker gets different populations, including across rank boundaries.
    samples = place(np.repeat(states, mesh.shape[axis], axis=0), mesh, axis)
    return h, states, samples


def _prepare(action, samples, stream):
    return prepare_discrete_connections(
        action,
        samples,
        operator_streaming=stream,
        operator_streaming_chunk_size=3 if stream else None,
    )


def check_diagonal_rows(mesh):
    """Check each owned slice without collecting the global sample buffer."""
    h, states, samples = _problem(mesh)
    parts = mesh.shape[mesh.axis_names[0]]
    matrix = independent_matrix(4, "ising")
    psi = np.exp(0.125 * states.sum(-1))
    for op, width, reference in ((h, 5, matrix), (h @ h, 25, matrix @ matrix)):
        for stream in (False, True):
            with jax.transfer_guard_device_to_host("disallow_explicit"):
                xp, mels, owners = _prepare(op, samples, stream)
                assert owners is None
                assert mels.shape == (len(samples), width)
                assert xp.shape == (len(samples), width, 4)
                ratios = jnp.exp(0.125 * (xp - samples[:, None]).sum(-1))
                values = jax.block_until_ready((mels * ratios).sum(-1))
            expected = np.repeat((reference @ psi) / psi, parts)
            check_slices(values, expected, partitions=parts, atol=1e-5, rtol=2e-5)


def test_diagonal_rows_on_mixed_mesh():
    n = jax.device_count()
    if n < 4 or n % 4:
        pytest.skip("requires a sample axis and pairs of tensor workers")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 2 if n == 4 else n // 4,
        mesh_operator_axis_size=1 if n == 4 else 2,
    ):
        check_diagonal_rows(tensor_mesh())


def test_compiled_symbolic_rows_keep_the_same_collectives_as_raw_rows():
    if jax.device_count() < 2:
        pytest.skip("requires multiple sample shards")
    with execution():
        mesh = work_mesh()
        h, _, samples = _problem(mesh)
        p = place(np.float32(0.125), mesh)

        def compile_and_run(action):
            def values(weight, batch):
                xp, mels, _ = _prepare(action, batch, False)
                delta = (xp - batch[:, None]).sum(-1)
                return (mels * jnp.exp(weight * delta)).sum(-1)

            forward = jax.jit(values).lower(p, samples).compile()
            backward = (
                jax.jit(jax.grad(lambda w, batch: values(w, batch).sum()))
                .lower(p, samples)
                .compile()
            )
            with jax.transfer_guard_device_to_host("disallow_explicit"):
                result = jax.block_until_ready((forward(p, samples), backward(p, samples)))
            for executable in (forward, backward):
                assert "callback" not in executable.as_text().lower()
            assert not _COLLECTIVE.findall(forward.as_text())
            assert _COLLECTIVE.findall(backward.as_text()) == ["all-reduce"]
            return result

        original = compile_and_run(h.replace(_estimator_kernel=None))
        narrower = compile_and_run(h)
        for got, want in zip(narrower, original, strict=True):
            np.testing.assert_allclose(got, want, atol=1e-5, rtol=2e-5)
