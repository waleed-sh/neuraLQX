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


"""Exercise distinct live tile counts on sample workers and across ranks."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.sharding.operators.dispatch import sharded_operator_term_values
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.tensor_parallel import tensor_mesh
from neuralqx.vqs.core.evaluation import evaluate_log_values
from neuralqx.vqs.estimators.kernels import _sharded_local_values_from_connections
from neuralqx.vqs.estimators.kernels import discrete_operator_terms_local_values
from neuralqx.vqs.estimators.kernels import local_values_from_operator_term_buckets
from neuralqx.vqs.estimators.kernels import prepare_discrete_connections
from neuralqx.vqs.estimators.operators import OperatorTerm
from neuralqx.vqs.estimators.sharded import chunked_model_layout
from neuralqx.vqs.expectation.forces import _statistics_and_forces
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]

_COLLECTIVE = re.compile(
    r"= [^\n]*?\s(all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(",
    re.I,
)


def _model(p, x):
    return p * x[:, 0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("tensor", [False, True])
def test_compiled_buckets_keep_operator_data_and_coefficients_dynamic(stream, tensor):
    n = jax.device_count()
    with execution(samples=not tensor, tensor=n if tensor else 1):
        mesh = tensor_mesh() if tensor else work_mesh()
        width = 9
        h = levels(width)
        p = place(
            np.arange(n, dtype=np.float32) * 0.012,
            mesh,
            mesh.axis_names[-1] if tensor else None,
        )
        x = np.arange(5 * n, dtype=np.int32) % width
        samples = place(x[:, None], mesh, None if tensor else mesh.axis_names[0])

        def model(params, data):
            return data[:, 0] * params.sum()

        for scale in (0.25, -0.5):
            a = np.tril(np.full((width, width), scale, np.float32))
            b = np.diag(np.arange(width, dtype=np.float32))
            ops = (
                OperatorTerm(MatrixRows(h, place(a, mesh))),
                OperatorTerm(
                    MatrixRows(h, place(b, mesh)), place(np.float32(scale), mesh)
                ),
            )
            actual = discrete_operator_terms_local_values(
                model,
                p,
                samples,
                ops,
                chunk_size=7,
                operator_sharding=False,
                operator_streaming=stream,
                operator_streaming_chunk_size=3,
            )
            psi = np.exp(np.asarray(p).sum() * np.arange(width))
            expected = ((a + scale * b) @ psi) / psi
            check_slices(actual, expected[x], partitions=1 if tensor else n, rtol=3e-6)


@pytest.mark.parametrize("chunk", [None, 7])
def test_tensor_groups_share_a_tile_schedule_without_evaluating_invalid_padding(chunk):
    needs_tensor_group()
    with execution(tensor=2):
        mesh = tensor_mesh()
        axis, _, tensor = mesh.axis_names
        layout = NamedSharding(mesh, P(axis))
        rows = 5 * mesh.shape[axis]
        weights = np.arange(8, dtype=np.float32) * 0.001
        p = place(weights, mesh, tensor)
        x = np.arange(1, rows + 1, dtype=np.float32)[:, None]
        delta = np.log1p(1 / x[:, 0])

        def model(params, z):
            return (jnp.log(z) * params[None]).sum(-1)

        def loss(params, samples, targets, mels):
            values = _sharded_local_values_from_connections(
                model,
                params,
                samples,
                targets,
                mels,
                None,
                chunk_size=chunk,
                layout=layout,
            )
            return values.sum(), values

        run = jax.jit(jax.value_and_grad(loss, has_aux=True))
        for width in (0, 3, 17):
            # The first tensor group has no live entries, even when the
            # second group takes the dense arm. Its log domain excludes NaN.
            m = np.zeros((rows, 17), dtype=np.float32)
            m[5:, :width] = 1
            y = np.where(m[..., None] != 0, x[:, None, :] + 1, np.float32(np.nan))
            (_, values), grad = run(p, *(place(v, mesh, axis) for v in (x, y, m)))
            expected = m.sum(-1) * np.exp(weights.sum() * delta)
            check_slices(values, expected, partitions=mesh.shape[axis], rtol=2e-6)
            np.testing.assert_allclose(
                grad, np.full_like(weights, expected @ delta), rtol=3e-6
            )


def check_connection_tiles(chunk=31):
    """Check sample ownership, independent decisions and a single parameter reduction."""
    mesh = work_mesh(reverse=True)
    layout = NamedSharding(mesh, P("chains"))
    replicated = NamedSharding(mesh, P())
    n, width = jax.device_count(), 23
    weights = np.zeros((width, width), np.float32)
    weights[1, [1, 5, 15]] = (1, -0.5, 2)
    weights[2] = np.linspace(-1, 1, width, dtype=np.float32)
    op = MatrixRows(levels(width), jax.device_put(weights, replicated))
    param = jax.device_put(np.float32(0.01), replicated)

    def evaluate(p, x, y, m):
        return _sharded_local_values_from_connections(
            _model, p, x, y, m, None, chunk_size=chunk, layout=layout
        )

    forward = jax.jit(evaluate)
    backward = jax.jit(jax.grad(lambda *args: evaluate(*args).sum()))
    # Rotate which workers skip the network, stream sparse tiles or run a
    # dense batch. Any collective inside a conditional could deadlock here.
    for offset in range(3):
        labels = np.repeat((np.arange(n, dtype=np.int32) + offset) % 3, 29)
        samples = jax.make_array_from_callback(
            (len(labels), 1), layout, lambda ix, data=labels: data[:, None][ix]
        )
        with jax.transfer_guard_device_to_host("disallow_explicit"):
            targets, mels, owners = prepare_discrete_connections(
                op,
                samples,
                operator_streaming=False,
                operator_streaming_chunk_size=None,
            )
        assert owners is None
        check_slices(mels, weights[labels], partitions=n)
        args = (param, samples, targets, mels)
        if offset == 0:
            fwd = forward.lower(*args).compile()
            bwd = backward.lower(*args).compile()
            assert not _COLLECTIVE.findall(fwd.as_text())
            calls = _COLLECTIVE.findall(bwd.as_text())
            assert calls == ["all-reduce"], calls
            forward(*args)
            backward(*args)
        with jax.no_tracing(), jax.transfer_guard_device_to_host("disallow_explicit"):
            rows = forward(*args)
            grad = backward(*args)
        delta = np.arange(width)[None, :] - labels[:, None]
        terms = weights[labels] * np.exp(0.01 * delta)
        check_slices(rows, terms.sum(-1), partitions=n, rtol=2e-5, atol=3e-6)
        check_slices(grad, (terms * delta).sum(), partitions=1, rtol=2e-5, atol=3e-5)


@pytest.mark.parametrize("chunk", [None, 31])
def test_independent_tile_schedules_preserve_ownership(chunk):
    check_connection_tiles(chunk)


@pytest.mark.parametrize("shard_terms", [False, True])
@pytest.mark.parametrize("chunk", [None, 7])
def test_stacked_rows_and_pullback_keep_uneven_buckets_local(shard_terms, chunk):
    mesh = work_mesh(reverse=True)
    n = mesh.size
    axis = mesh.axis_names[0]
    layout = NamedSharding(mesh, P(axis))
    replicated = NamedSharding(mesh, P())
    owners = replicated if shard_terms else layout
    buckets = layout if shard_terms else NamedSharding(mesh, P(None, axis))
    labels = np.repeat(np.arange(n, dtype=np.int32) % 3, 5)
    samples = jax.device_put(labels[:, None], owners)
    p = jax.device_put(np.float32(0.125), replicated)
    targets, weights = [], []
    expected, derivative = np.zeros(len(labels)), 0.0
    for width in (2, 5):
        y = np.arange(n * len(labels) * width).reshape(n, len(labels), width) % 3
        w = (np.arange(n)[:, None, None] + 1) * (y < labels[None, :, None])
        delta = y - labels[None, :, None]
        terms = w * np.exp(0.125 * delta)
        expected += terms.sum(axis=(0, 2))
        derivative += (terms * delta).sum()
        # A nonphysical padding value must never reach the model.
        targets.append(
            jax.device_put(np.where(w, y, -999).astype(np.int32)[..., None], buckets)
        )
        weights.append(jax.device_put(w.astype(np.float32), buckets))

    def evaluate(param, x, y, w):
        return local_values_from_operator_term_buckets(
            _model,
            param,
            x,
            y,
            w,
            chunk_size=chunk,
            layout=layout,
            shard_terms=shard_terms,
        )

    args = (p, samples, tuple(targets), tuple(weights))
    fwd = jax.jit(evaluate).lower(*args).compile()
    bwd = jax.jit(jax.grad(lambda *xs: evaluate(*xs).sum())).lower(*args).compile()
    calls = _COLLECTIVE.findall(fwd.as_text())
    assert calls == (["all-reduce"] if shard_terms else [])
    assert set(_COLLECTIVE.findall(bwd.as_text())) <= {"all-reduce"}
    check_slices(fwd(*args), expected, partitions=1 if shard_terms else n, rtol=2e-5)
    check_slices(bwd(*args), derivative, partitions=1, rtol=2e-5)


@pytest.mark.parametrize("chunk", [None, 13])
def test_covariance_summary_reduces_moments_and_forces_without_gathering_samples(chunk):
    mesh = work_mesh(reverse=True)
    layout = NamedSharding(mesh, P("chains"))
    rng = np.random.default_rng(42)
    x = rng.normal(size=(jax.device_count() * 5, 17, 7)).astype(np.float32)
    e = (0.25 * x[..., 0] + x[..., 1]).astype(np.float32)
    p = jax.device_put(np.float32(0.125), NamedSharding(mesh, P()))
    samples = jax.device_put(x, layout)
    work = chunked_model_layout(samples, p, chunk)
    flat = samples.reshape(-1, x.shape[-1])
    logs = evaluate_log_values(_model, p, flat, chunk_size=chunk)
    check_slices(logs, 0.125 * x[..., 0].reshape(-1), partitions=mesh.size)

    def covariance(w, samples, values):
        return _statistics_and_forces(
            _model,
            lambda params, state: params,
            w,
            {},
            samples,
            values,
            chunk,
            layout=work,
        )

    args = p, samples, jax.device_put(e, layout)
    executable = jax.jit(covariance).lower(*args).compile()
    calls = _COLLECTIVE.findall(executable.as_text())
    assert calls and set(calls) == {"all-reduce"}, calls
    stats, force = executable(*args)
    centered = e.astype(np.float64) - np.mean(e, dtype=np.float64)
    check_slices(stats.mean, e.mean(), partitions=1, atol=1e-6)
    check_slices(stats.variance, e.var(), partitions=1, atol=1e-6)
    check_slices(force, np.mean(centered * x[..., 0]), partitions=1, atol=1e-6)


def test_operator_and_sample_workers_do_not_reduce_inside_divergent_scans():
    n = jax.device_count()
    if n < 4 or n % 2:
        pytest.skip("requires independent sample and operator axes")
    weights = np.tril(np.ones((11, 11), np.float32))
    op = MatrixRows(levels(11), jnp.asarray(weights))
    terms = (OperatorTerm(op), OperatorTerm(op.replace(matrix=op.matrix.T)))
    # Each operator worker sees opposite sparsity on the two sample shards.
    # An unaligned chunk also catches a global scan of the reference states.
    labels = np.repeat(np.array([0, 10], np.int32), n * 8)
    with execution(operators=True):
        plan = plan_operator_dispatch((11, 11), sample_count=len(labels), enabled=True)
        assert plan.uses_sample_axis
        samples = jax.device_put(
            labels[:, None], NamedSharding(plan.mesh, P(plan.sample_axis))
        )

        def total(p, x):
            rows = sharded_operator_term_values(
                _model,
                p,
                terms,
                x,
                chunk_size=13,
                enabled=True,
                operator_streaming=False,
                operator_streaming_chunk_size=None,
            )
            return rows.sum()

        p = jnp.array(0.02, jnp.float32)
        exe = jax.jit(jax.grad(total)).lower(p, samples).compile()
        # The source and target derivatives and the operator row reduction
        # can communicate only after local control flow has finished.
        hlo = exe.as_text()
        calls = _COLLECTIVE.findall(hlo)
        assert calls and set(calls) == {"all-reduce"}, calls
        assert not _COLLECTIVE.search(hlo.split("ENTRY ", 1)[0])
        delta = np.arange(11)[None, :] - labels[:, None]
        expected = ((weights + weights.T)[labels] * np.exp(0.02 * delta) * delta).sum()
        np.testing.assert_allclose(exe(p, samples), expected, rtol=2e-5)
