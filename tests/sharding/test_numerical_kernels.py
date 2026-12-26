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


"""Device ownership, collective traffic and accuracy of spectral and statistical kernels."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.optimizer import QGTJacobianDense
from neuralqx.optimizer import qgt_jacobian_dense
from neuralqx.optimizer import qgt_onthefly
from neuralqx.optimizer import solver
from neuralqx.optimizer._qgt_diagonal import _diagonal
from neuralqx.utils.stats import online_statistics
from neuralqx.utils.stats import statistics
from neuralqx.utils.stats.online import _online_update
from tests.optimizers.geometry.reference import state_for
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group
from tests.sharding.layouts import place
from tests.sharding.layouts import work_mesh
from tests.sharding.optimizers.geometry import geometry_case
from tests.sharding.optimizers.natural_gradient import check_energy_step
from tests.utils.test_autocorrelation import direct_time
from tests.vqs.reference import state_and_batch

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]

# Only match executable operations. Source locations, function names and
# collective-done instructions must not change the measured communication.
_COLLECTIVES = re.compile(
    r"= [^\n]*?\s(all-gather|all-reduce|all-to-all|collective-permute|reduce-scatter)(?:-start)?\(",
    re.I,
)


def _collectives(exe):
    return _COLLECTIVES.findall(exe.as_text())


def _global(raw, mesh):
    return jax.make_array_from_callback(
        raw.shape, NamedSharding(mesh, P("chains", None)), lambda ix: raw[ix]
    )


def check_lag_kernels():
    """Compare local FFTs and streaming cross-batch products on disjoint chains."""
    mesh = work_mesh(reverse=True)
    rng = np.random.default_rng(907)
    size = (4 * jax.device_count(), 137)
    raw = (rng.normal(size=size) + 1j * rng.normal(size=size)).astype(np.complex64)
    raw[:, 1:] += 0.7 * raw[:, :-1]
    expected = direct_time(raw, 47)
    a, b = _global(raw[:, :41], mesh), _global(raw[:, 41:], mesh)
    both = _global(raw, mesh)
    if jax.process_count() > 1:
        assert not both.is_fully_addressable
    # A cached stream must remain chain-sharded across separate jit calls.
    # Updating its products needs no collective until statistics are read.
    accumulator = online_statistics(a, max_lag=47)
    update = _online_update.lower(accumulator, b).compile()
    assert not _collectives(update)
    updated = update(accumulator, b)
    for leaf in updated.lags:
        assert leaf.sharding.is_equivalent_to(
            NamedSharding(mesh, P("chains")), leaf.ndim
        )
    check_slices(
        updated.to_stats().tau_int, np.asarray(expected), partitions=1, atol=3e-5
    )

    def stream(x, y):
        return online_statistics(x, max_lag=47).update(y).to_stats()

    for function, args in (
        (lambda x: statistics(x, method="fft", max_lag=47), (both,)),
        (stream, (a, b)),
    ):
        executable = jax.jit(function).lower(*args).compile()
        stats = executable(*args)
        # Only the reduced lag vector and scalar summaries may cross ranks.
        calls = _collectives(executable)
        assert calls and set(calls) == {"all-reduce"}, calls
        for line in executable.as_text().splitlines():
            match = _COLLECTIVES.search(line)
            if match:
                # A misplaced sum could send a matrix through an all-reduce.
                # Reject any individual payload larger than the lag window.
                for shape in re.findall(
                    r"\b[a-z]+[0-9]+\[([0-9,]+)\]", line[: match.start(1)]
                ):
                    assert np.prod([int(n) for n in shape.split(",")]) <= 48, line
        check_slices(stats.tau_int, np.asarray(expected), partitions=1, atol=3e-5)
        check_slices(stats.mean, raw.mean(), partitions=1, atol=2e-6)
        check_slices(
            stats.error,
            np.asarray(np.sqrt(np.var(raw) * 2 * expected / raw.size)),
            partitions=1,
            atol=2e-6,
        )


def test_lag_kernels_do_not_replicate_chain_histories():
    check_lag_kernels()


def test_default_statistics_skip_fft_and_communicate_only_summaries():
    x = _global(
        np.arange(128 * jax.device_count(), dtype=np.float32).reshape(-1, 32),
        work_mesh(),
    )
    for method in ("auto", "blocking"):
        executable = (
            jax.jit(lambda y, method=method: statistics(y, method=method))
            .lower(x)
            .compile()
        )
        assert set(_collectives(executable)) == {"all-reduce"}
        assert not re.search(r"= [^\n]*?\sfft\(", executable.as_text(), re.I)
        assert np.isfinite(executable(x).error)


@pytest.mark.parametrize("build", [qgt_onthefly, qgt_jacobian_dense])
@pytest.mark.parametrize("mode", ["real", "complex", "holomorphic"])
@pytest.mark.parametrize("weights", ["uniform", "empty-partition"])
def test_diagonal_includes_between_partition_variation_and_zero_weight_ranks(
    build, mode, weights
):
    with execution():
        geometry_case(
            build,
            mode,
            weights,
            4,
            "cg" if build is qgt_onthefly else "smooth",
            scale=0.23,
        )


def test_chunked_metric_diagonal_only_communicates_after_local_scan():
    mesh = work_mesh()
    state = state_for("real")
    raw = np.arange(64 * jax.device_count(), dtype=np.int32).reshape(-1, 8, 1) % 4
    x = place(raw, mesh, "chains")
    weights = place(np.ones(raw.shape[:-1], np.float32), mesh, "chains")
    op = qgt_onthefly(
        state,
        samples=x,
        sample_weights=weights,
        chunk_size=5,
        mode="real",
        diag_scale=0.1,
    )
    exe = _diagonal.lower(op, layout=x.sharding).compile()
    text = exe.as_text()
    assert set(_collectives(exe)) == {"all-reduce"}
    # A collective inside a loop would synchronize all devices per chunk.
    bodies = re.findall(r"body=%([\w.\-]+)", text)
    assert bodies, "expected a streamed derivative pass"
    for name in bodies:
        body = text.split("%" + name + " ", 1)[1].split("\n}", 1)[0]
        assert not _COLLECTIVES.search(body)


def test_materializing_scaled_metric_adds_no_collective_to_gram_product():
    mesh = work_mesh()
    J = place(
        np.arange(jax.device_count() * 64, dtype=np.float32).reshape(-1, 4),
        mesh,
        "chains",
    )

    def materialize(j, scale):
        return QGTJacobianDense(jacobian=j, diag_scale=scale).to_dense()

    plain = jax.jit(materialize).lower(J, None).compile()
    scaled = jax.jit(materialize).lower(J, 0.27).compile()
    assert _collectives(plain) == _collectives(scaled) == ["all-reduce"]


def test_replicated_psd_solve_needs_no_distributed_communication():
    mesh = work_mesh()
    a = place(np.diag(np.array([-1.0, 0.0, 1e-8, 0.5, 1.0], np.float32)), mesh)
    b = place(np.ones(5, np.float32), mesh)

    def solve(A, rhs):
        return solver.pinv_smooth(A, rhs, psd=True)[0]

    executable = jax.jit(solve).lower(a, b).compile()
    assert not _collectives(executable)
    check_slices(
        executable(a, b), np.asarray([0.0, 0.0, 0.0, 2.0, 1.0]), partitions=1, atol=1e-6
    )


@pytest.mark.parametrize("build", [qgt_onthefly, qgt_jacobian_dense])
def test_scaled_sr_preserves_tensor_partitions(build):
    needs_tensor_group()
    with execution(operators=True, tensor=2):
        check_energy_step(build, solver.cg, 2, scale=0.2)


def test_scaling_does_not_add_a_norm_reduction_to_each_krylov_iteration():
    mesh = work_mesh()
    J = place(
        np.random.default_rng(42)
        .standard_normal((jax.device_count() * 32, 8))
        .astype(np.float32),
        mesh,
        "chains",
    )
    b = place(np.ones(8, np.float32), mesh)

    def solve(j, b, scale):
        metric = QGTJacobianDense(jacobian=j, diag_shift=0.1, diag_scale=scale)
        return metric.solve(solver.cg, b)[0]

    def in_loop(scale):
        executable = jax.jit(solve).lower(J, b, scale).compile()
        text = executable.as_text()
        assert set(_collectives(executable)) == {"all-reduce"}
        names = re.findall(r"body=%([\w.\-]+)", text)
        assert names
        return [
            _COLLECTIVES.findall(text.split("%" + name + " ", 1)[1].split("\n}", 1)[0])
            for name in names
        ]

    baseline = in_loop(None)
    assert any(baseline)
    assert in_loop(0.25) == baseline


def check_precision_target():
    """Compare global adaptive stopping with replay of the same chain batches."""
    chains = 2 * jax.device_count()
    state, (_, _, op), _, _ = state_and_batch(chains=chains)
    reference, _, _, _ = state_and_batch(chains=chains)
    draws = []
    for _ in range(2):
        reference.sample()
        draws.append(reference.local_estimators(op).data)
    expected = statistics(jnp.concatenate(draws, axis=1), max_lag=11)
    actual = state.expect_to_precision(
        op, atol=100, max_lag=11, min_samples_per_chain=12, max_batches=2
    )
    assert int(actual.n_samples) == 12 * chains
    assert not state.samples.sharding.is_fully_replicated
    for name in ("mean", "error", "tau_int"):
        check_slices(
            getattr(actual, name),
            np.asarray(getattr(expected, name)),
            partitions=1,
            atol=2e-5,
        )


def test_precision_target_stops_on_global_batch_statistics():
    with execution():
        check_precision_target()
