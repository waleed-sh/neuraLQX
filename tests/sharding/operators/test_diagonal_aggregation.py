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
from tests.operators.symbolic.compiler.test_group_activity import _host_calls
from tests.operators.symbolic.reference import spin_space
from tests.operators.symbolic.test_physics import hamiltonian
from tests.operators.symbolic.test_physics import independent_matrix
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh
from tests.sharding.vqs.test_connection_tiles import _COLLECTIVE

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def _problem(mesh, *, deduplicate=False):
    # Guarded exchanges give each owner a different pattern of inactive slots.
    model = "heisenberg" if deduplicate else "ising"
    h = hamiltonian(spin_space(0.5, 4), model).compile(
        deduplicate_connected_components=deduplicate
    )
    assert h._estimator_view is not None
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


def test_batch_partitioning_and_site_partitioning_are_distinct():
    """Only a split site axis rules out selecting whole local descriptors."""
    from jax.sharding import AxisType
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec
    from neuralqx.operator.symbolic.compiler.lowering.access import local_axis

    mesh = jax.make_mesh((2,), ("part",), axis_types=(AxisType.Explicit,))

    def source(*axes):
        layout = NamedSharding(mesh, PartitionSpec(*axes))
        return jax.ShapeDtypeStruct((2, 4, 4), jnp.int32, sharding=layout)

    with jax.set_mesh(mesh):
        samples = source("part")
        sites = source(None, None, "part")
        assert not local_axis(samples)
        assert local_axis(samples, samples.ndim - 1)
        assert local_axis(sites)
        assert not local_axis(sites, sites.ndim - 1)


def _compile_without_host_calls(fn, *args):
    """Inspect operations before compilation and collectives after partitioning."""
    lowered = jax.jit(fn).lower(*args)
    assert not _host_calls(lowered)
    return lowered.compile()


def _check_packed_exchanges(h, states, samples, parts, matrix):
    """Check public compaction separately from the fixed-slot estimator."""
    executable = _compile_without_host_calls(h.get_conn_padded, samples)
    assert not _COLLECTIVE.findall(executable.as_text())
    with jax.transfer_guard_device_to_host("disallow_explicit"):
        targets, weights = jax.block_until_ready(executable(samples))

    # Each source has a diagonal entry followed by the unequal adjacent
    # pairs in bond order. The public wrapper restores the source in padding.
    rows = np.repeat(states[:, None, :], 4, axis=1)
    mels = np.zeros((len(states), 4))
    labels = {tuple(x): i for i, x in enumerate(states)}
    for i, x in enumerate(states):
        mels[i, 0] = matrix[i, i].real
        for slot, j in enumerate(np.flatnonzero(x[:-1] != x[1:]), 1):
            rows[i, slot, j : j + 2] = x[j : j + 2][::-1]
            mels[i, slot] = matrix[i, labels[tuple(rows[i, slot])]].real
    check_slices(targets, np.repeat(rows, parts, axis=0), partitions=parts)
    check_slices(weights, np.repeat(mels, parts, axis=0), partitions=parts, atol=1e-6)


def check_diagonal_rows(mesh, *, deduplicate=False):
    """Check each owned slice without collecting the global sample buffer."""
    h, states, samples = _problem(mesh, deduplicate=deduplicate)
    parts = mesh.shape[mesh.axis_names[0]]
    matrix = independent_matrix(4, "heisenberg" if deduplicate else "ising")
    if deduplicate:
        _check_packed_exchanges(h, states, samples, parts, matrix)
    psi = np.exp(0.125 * (states @ np.arange(1, 5)))
    k = 4 if deduplicate else 5
    for op, width, reference in ((h, k, matrix), (h @ h, k * k, matrix @ matrix)):
        for stream in (False, True):
            with jax.transfer_guard_device_to_host("disallow_explicit"):
                xp, mels, owners = _prepare(op, samples, stream)
                assert owners is None
                assert mels.shape == (len(samples), width)
                assert xp.shape == (len(samples), width, 4)
                delta = ((xp - samples[:, None]) * jnp.arange(1, 5)).sum(-1)
                ratios = jnp.exp(0.125 * delta)
                values = jax.block_until_ready((mels * ratios).sum(-1))
            expected = np.repeat((reference @ psi) / psi, parts)
            check_slices(values, expected, partitions=parts, atol=1e-5, rtol=2e-5)


@pytest.mark.parametrize("deduplicate", [False, True])
def test_mixed_mesh_rows_up_to_all_three_axes(deduplicate):
    """Use the CI eight-device selection for a nontrivial 2 x 2 x 2 mesh."""
    n = jax.device_count()
    if n < 4 or n % 4:
        pytest.skip("requires a sample axis and pairs of tensor workers")
    with execution(
        operators=True,
        tensor=2,
        mesh_sample_axis_size=n // 2 if n == 4 else n // 4,
        mesh_operator_axis_size=1 if n == 4 else 2,
    ):
        check_diagonal_rows(tensor_mesh(), deduplicate=deduplicate)


@pytest.mark.parametrize("deduplicate", [False, True])
def test_compiled_symbolic_rows_keep_the_same_collectives_as_raw_rows(deduplicate):
    if jax.device_count() < 2:
        pytest.skip("requires multiple sample shards")
    with execution():
        mesh = work_mesh()
        h, _, samples = _problem(mesh, deduplicate=deduplicate)
        p = place(np.float32(0.125), mesh)

        def compile_and_run(action):
            def values(weight, batch):
                xp, mels, _ = _prepare(action, batch, False)
                delta = ((xp - batch[:, None]) * jnp.arange(1, 5)).sum(-1)
                return (mels * jnp.exp(weight * delta)).sum(-1)

            forward = _compile_without_host_calls(values, p, samples)
            backward = _compile_without_host_calls(
                jax.grad(lambda w, batch: values(w, batch).sum()), p, samples
            )
            with jax.transfer_guard_device_to_host("disallow_explicit"):
                result = jax.block_until_ready(
                    (forward(p, samples), backward(p, samples))
                )
            assert not _COLLECTIVE.findall(forward.as_text())
            assert _COLLECTIVE.findall(backward.as_text()) == ["all-reduce"]
            return result

        original = compile_and_run(h.replace(_estimator_kernel=None))
        optimized = compile_and_run(h)
        for got, want in zip(optimized, original, strict=True):
            np.testing.assert_allclose(got, want, atol=1e-5, rtol=2e-5)
