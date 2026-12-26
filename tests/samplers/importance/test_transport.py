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


"""Forward draws and reverse densities of sparse, directed operator blur kernels."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import Squared
from neuralqx.operator import SumOperator
from neuralqx.operator.wrappers import PenaltyCost
from neuralqx.sampler import OperatorBlur
from neuralqx.sampler.importance.blur import blur_operators
from neuralqx.sampler.importance.blur import blur_samples
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from ..reference import assert_frequencies
from ..reference import log_table_values

# State 3 is isolated, state 0 has two outgoing edges and state 2 has one.
# Matrix entry A[t,s] defines a ket transition from s to t.
DIRECTED = np.array([[2, 0, 1j, 0], [1, 0, 0, 0], [-3j, 2, 0, 0], [0, 0, 0, -1]])
SYMMETRIC = np.array([[0, 1, 1, 0], [1, 0, 0, 0], [1, 0, 0, 1], [0, 0, 1, 0]])
DIAGONAL = np.diag([1, -3, 0, 2])
LOGS = np.array([0.42, -0.75, 0.15, 0.61])
PHASE = np.array([1.3, -1.7, 0.1, 0.9])


class CompactRows(MatrixRows):
    def get_conn_compact(self, states):
        x, m = self.get_conn_padded(states)
        return (
            x.reshape(-1, states.shape[-1]),
            m.ravel(),
            jnp.repeat(jnp.arange(len(states)), m.shape[1]),
        )

    @property
    def adjoint(self):
        return self if self.hermitian else super().adjoint


class DegreeRows(CompactRows):
    def get_conn_offdiagonal_degrees(self, states):
        i = states[:, 0]
        return jnp.sum(
            (self.matrix[i] != 0) & (jnp.arange(self.max_conn_size) != i[:, None]),
            axis=1,
        )


class DiagonalRows(CompactRows):
    @property
    def is_diagonal(self):
        return True


class NoConnections(MatrixRows):
    @property
    def max_conn_size(self):
        return 0

    def _get_conn_padded_kernel(self, x):
        return jnp.empty((0, 1), x.dtype), jnp.empty((0,), self.dtype)


def transport(matrix, move):
    columns = (np.asarray(matrix) != 0).T.copy()
    np.fill_diagonal(columns, False)
    kernel = np.zeros(columns.shape)
    for i, targets in enumerate(columns):
        if targets.any():
            kernel[i, targets] = move / targets.sum()
        kernel[i, i] = 1 - kernel[i].sum()
    return kernel


@pytest.mark.parametrize("kind", [MatrixRows, CompactRows, DegreeRows])
@pytest.mark.parametrize("shape", ["directed", "symmetric", "mixture", "diagonal"])
@pytest.mark.parametrize("exponent,move", [(0.7, 0.25), (1.6, 0.75)])
def test_sampling_transport_and_log_density_derivative(kind, shape, exponent, move):
    h = levels(4)
    if shape == "mixture":
        matrices = [DIRECTED, DIAGONAL]
        ops = [
            kind(h, jnp.asarray(DIRECTED)),
            (
                DiagonalRows(h, jnp.asarray(DIAGONAL), hermitian=True)
                if kind is not MatrixRows
                else kind(h, jnp.asarray(DIAGONAL), hermitian=True)
            ),
        ]
        operator = SumOperator(tuple(ops))
    else:
        matrix = {"directed": DIRECTED, "symmetric": SYMMETRIC, "diagonal": DIAGONAL}[
            shape
        ]
        matrices = [matrix]
        cls = DiagonalRows if kind is not MatrixRows and shape == "diagonal" else kind
        operator = cls(h, jnp.asarray(matrix), hermitian=shape != "directed")
    spec = OperatorBlur(operator, probability=move, chunk_size=128)
    pairs = blur_operators(spec, h)
    kernel = sum(transport(a, move) for a in matrices) / len(matrices)
    reps = 384
    sources = np.repeat(np.arange(4), reps)
    initial = jnp.asarray(sources, dtype=jnp.int32).reshape((4, reps, 1))
    moved, density, score = blur_samples(
        spec,
        pairs,
        log_table_values,
        jnp.asarray(LOGS + 1j * PHASE),
        initial,
        exponent,
        jax.random.key(42),
        17,
    )
    assert moved.shape == initial.shape and density.shape == score.shape == (4, reps)
    out = np.asarray(moved[..., 0]).ravel()
    counts = np.bincount(4 * sources + out, minlength=16).reshape((4, 4))
    assert_frequencies(counts, reps, kernel)
    measure = np.exp(exponent * LOGS) @ kernel
    assert measure.sum() == pytest.approx(np.exp(exponent * LOGS).sum())
    np.testing.assert_allclose(density.ravel(), np.log(measure)[out], atol=2e-6)
    eps = 1e-5
    finite_difference = (
        np.log(np.exp((exponent + eps) * LOGS) @ kernel)
        - np.log(np.exp((exponent - eps) * LOGS) @ kernel)
    ) / (2 * eps)
    np.testing.assert_allclose(
        score.ravel(), finite_difference[out] - np.mean(LOGS[sources]), atol=2e-6
    )


def test_empty_connectivity_preserves_every_sample_and_score():
    h = levels(4)
    spec = OperatorBlur(
        NoConnections(h, jnp.asarray(DIAGONAL)), probability=0.8, chunk_size=3
    )
    x = jnp.array([[[0], [2]], [[3], [1]]])
    y, d, s = blur_samples(
        spec,
        blur_operators(spec, h),
        log_table_values,
        jnp.asarray(LOGS),
        x,
        1.3,
        jax.random.key(5),
        None,
    )
    np.testing.assert_array_equal(y, x)
    np.testing.assert_allclose(d, 1.3 * LOGS[np.asarray(x[..., 0])], atol=1e-6)
    np.testing.assert_allclose(s, LOGS[np.asarray(x[..., 0])] - LOGS.mean(), atol=1e-6)


def test_blur_wrappers_use_parent_connectivity_and_verify_space():
    h = levels(4)
    a = MatrixRows(h, jnp.asarray(DIRECTED))
    wrapped = PenaltyCost(Squared(a))
    pairs = blur_operators(OperatorBlur(wrapped), h)
    assert len(pairs) == 1 and pairs[0][0] is a
    np.testing.assert_array_equal(pairs[0][1].matrix, DIRECTED.conj().T)
    with pytest.raises(ValueError, match="different Hilbert"):
        blur_operators(OperatorBlur(a), levels(3))


class InterferingRows(MatrixRows):
    """Two paths per target interfere before a probability is assigned."""

    @property
    def max_conn_size(self):
        return 2 * self.matrix.shape[-1]

    def _get_conn_padded_kernel(self, x):
        row = self.matrix[x[0]]
        targets = jnp.tile(jnp.arange(row.size, dtype=x.dtype), 2)[:, None]
        return targets, jnp.concatenate([row + 1j, -1j * jnp.ones_like(row)])


class OptionalCompact(InterferingRows):
    def get_conn_compact(self, states):
        return None


@pytest.mark.parametrize("kind", [InterferingRows, OptionalCompact])
def test_destructive_interference_removes_a_blur_target_and_zero_source_is_never_drawn(
    kind,
):
    h = levels(4)
    spec = OperatorBlur(kind(h, jnp.asarray(DIRECTED)), probability=0.65, chunk_size=31)
    # State 2 is a wavefunction node. It can be reached from state 0 by blur.
    logs = LOGS.copy()
    logs[2] = -np.inf
    sources = np.repeat([0, 1, 3], 248)
    x = jnp.asarray(sources, dtype=jnp.int32)[:, None]
    moved, density, score = blur_samples(
        spec,
        blur_operators(spec, h),
        log_table_values,
        jnp.asarray(logs),
        x,
        0.8,
        jax.random.key(93),
        None,
    )
    kernel = transport(DIRECTED, 0.65)
    labels = np.asarray(moved[:, 0])
    counts = np.bincount(4 * sources + labels, minlength=16).reshape((4, 4))
    assert_frequencies(counts[[0, 1, 3]], 248, kernel[[0, 1, 3]])
    assert 2 in labels
    expected = np.exp(0.8 * logs) @ kernel
    np.testing.assert_allclose(density, np.log(expected)[labels], atol=2e-6)
    assert np.isfinite(score).all()


@pytest.mark.parametrize("chunk", [1, 3, 7])
def test_empty_compact_support_and_padding_preserve_identity(chunk):
    h = levels(4)
    spec = OperatorBlur(CompactRows(h, jnp.zeros((4, 4))), chunk_size=chunk)
    x = jnp.array([[2], [0], [1], [2], [3]])
    y, d, s = blur_samples(
        spec,
        blur_operators(spec, h),
        log_table_values,
        jnp.asarray(LOGS),
        x,
        1.1,
        jax.random.key(4),
        None,
    )
    np.testing.assert_array_equal(y, x)
    np.testing.assert_allclose(d, 1.1 * LOGS[np.asarray(x[:, 0])], atol=1e-6)
    assert np.isfinite(s).all()


@pytest.mark.integration
@pytest.mark.parametrize("kind", [MatrixRows, DegreeRows])
def test_variational_state_records_blurred_law_and_recovers_exact_born_mean(kind):
    from neuralqx.sampler import ImportanceSampling
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.vqs import VariationalState

    h = levels(4)
    spec = OperatorBlur(
        kind(h, jnp.asarray(DIRECTED)), probability=0.65, chunk_size=256
    )
    sampler = MetropolisLocal(
        h,
        n_chains=96,
        sweep_size=2,
        operator_blur=spec,
        importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
    )
    state = VariationalState(
        sampler=sampler,
        apply_fn=log_table_values,
        parameters=jnp.asarray(LOGS + 1j * PHASE),
        n_samples=3072,
        n_discard_per_chain=24,
        seed=399,
    )
    samples, _ = state.sample()
    labels = np.asarray(samples[..., 0])
    measure = np.exp(LOGS) @ transport(DIRECTED, spec.probability)
    born = np.exp(2 * LOGS)
    np.testing.assert_allclose(
        state.sample_measure.log_density, np.log(measure)[labels], atol=2e-6
    )
    expected = born[labels] / measure[labels]
    # The denominator sums 3,072 float32 weights in the single-precision run.
    tolerance = 8e-6 if not jax.config.x64_enabled else 1e-11
    np.testing.assert_allclose(
        state.sample_weights, expected / expected.sum(), rtol=tolerance
    )
    observable = np.array([0.3, -1.0, 2.0, 0.7])
    exact = born @ observable / born.sum()
    ratio = np.sum(expected * observable[labels]) / np.sum(expected)
    chain_influence = (expected * (observable[labels] - exact)).mean(
        axis=1
    ) / expected.mean()
    assert abs(ratio - exact) < 7 * chain_influence.std(ddof=1) / np.sqrt(
        sampler.n_chains
    )
