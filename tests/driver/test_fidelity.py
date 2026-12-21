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


"""Exhaust independent proposals, nodes and phase gauges for the joint-overlap estimator."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.driver import fidelity_expect_and_grad_joint
from tests.operators.reference import levels

from .reference import LOGS
from .reference import fidelity
from .reference import physical_gradient


def merge(params, model_state):
    return params, model_state


def log_value(variables, samples):
    table, offset = variables
    return table[samples[..., 0]] + offset


class TableState:
    apply_variables_kernel = staticmethod(log_value)
    merge_variables_kernel = staticmethod(merge)

    def __init__(
        self, h, table, labels, *, density=None, power=2.0, chunk=None, offset=0j
    ):
        self.hilbert = h
        self.parameters = jnp.asarray(table)
        self.model_state = jnp.asarray(offset)
        self.samples = jnp.asarray(labels, dtype=jnp.int32)[..., None]
        self.chunk_size = chunk
        self.machine_pow = power
        self.density = density

    def sampling_measure_for(self, samples):
        assert samples is self.samples
        return (
            None
            if self.density is None
            else SimpleNamespace(log_density=jnp.asarray(self.density))
        )


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "kind", ["born", "tempered", "uniform", "two-frozen", "one-frozen"]
)
@pytest.mark.parametrize("reverse", [False, True])
def test_pair_expectation_and_both_physical_gradients_across_independent_proposals(
    kind, reverse
):
    h = levels()
    tables = LOGS[:2].copy()
    counts = [np.array([1, 2, 3]), np.array([3, 1, 2])]
    powers = {
        "born": (2, 2),
        "tempered": (1, 4),
        "uniform": (0, 0),
        "two-frozen": (3, 4),
        "one-frozen": (2, 1),
    }[kind]
    explicit = (kind in ("two-frozen", "one-frozen"), kind == "two-frozen")
    for i in range(2):
        if not explicit[i] and powers[i]:
            tables[i].real = np.log(counts[i]) / powers[i]
        elif not explicit[i]:
            counts[i] = np.ones(3, dtype=int)
    pools = [np.repeat(np.arange(3), n) for n in counts]
    x, y = np.meshgrid(*pools, indexing="ij")
    states = []
    for i, labels in enumerate((x.ravel(), y.ravel())):
        # The unmatched tail must have no contribution, including to normalization.
        if i:
            labels = np.r_[labels, [0, 1, 1]]
        states.append(
            TableState(
                h,
                tables[i],
                labels,
                density=(np.log(counts[i][labels]) + 13 * i if explicit[i] else None),
                power=powers[i],
                chunk=3 if i else None,
                offset=(7 + 1.4j) * i,
            )
        )
    order = [1, 0] if reverse else [0, 1]
    stats, grad = fidelity_expect_and_grad_joint(*(states[i] for i in order))
    expected = physical_gradient(lambda z: fidelity(*z), tables)
    np.testing.assert_allclose(stats.mean, fidelity(*tables), atol=3e-6)
    assert int(stats.n_samples) == x.size
    for side, index in zip(("i", "j"), order, strict=True):
        np.testing.assert_allclose(grad[side], expected[index], atol=5e-6)
        np.testing.assert_allclose(np.sum(grad[side]), 0, atol=3e-6)


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "kind", ["same-ray", "orthogonal-phase", "disjoint-support", "shared-node"]
)
def test_normalized_overlap_at_exact_physical_boundaries(kind):
    h = levels()
    loc = np.arange(3)
    a = np.array([0.3 + 0.2j, -0.4 + 1j, 0.7 - 0.3j])
    if kind == "same-ray":
        b, target = a + 8.3 + 2.1j, 1
    elif kind == "orthogonal-phase":
        a, b, target = np.zeros(3, complex), 2j * np.pi * loc / 3, 0
    elif kind == "disjoint-support":
        a, b, target = (
            np.array([0.0, -np.inf, -np.inf]),
            np.array([-np.inf, 0.3, -0.2]),
            0,
        )
    else:
        a[1] = -np.inf
        b = np.array([-0.3j, -np.inf, 0.2 + 0.5j])
        target = fidelity(a, b)
    x, y = np.indices((3, 3))
    states = [
        TableState(h, t, s, density=np.zeros(s.shape), chunk=4)
        for t, s in ((a, x), (b, y))
    ]
    stat, gradient = fidelity_expect_and_grad_joint(*states)
    np.testing.assert_allclose(stat.mean, target, atol=3e-6)
    for v in gradient.values():
        assert np.isfinite(v).all()
        if kind != "shared-node":
            np.testing.assert_allclose(v, 0, atol=3e-6)
        else:
            assert v[1] == 0


@pytest.mark.jaxjit
def test_ratio_statistics_retain_independent_chain_boundaries():
    h = levels()
    x = np.array([[0, 0, 1, 0], [1, 1, 2, 1], [2, 2, 0, 2]])
    y = np.array([[1, 1, 0, 1], [2, 2, 1, 2], [0, 0, 2, 0]])
    a, b = np.exp(LOGS[:2])
    numer = (a[x].conj() * b[x] * b[y].conj() * a[y]).real
    denom = abs(a[x]) ** 2 * abs(b[y]) ** 2
    mean = numer.sum() / denom.sum()
    influence = (numer - mean * denom) / denom.mean()
    # Split each physical chain in half to assess between-chain variation.
    split = influence.reshape(6, 2)
    expected_error = np.std(influence.mean(axis=1)) / np.sqrt(len(x))
    expected_rhat = np.sqrt(0.5 + np.var(split.mean(axis=1)) / np.var(influence))
    stat, _ = fidelity_expect_and_grad_joint(
        TableState(h, LOGS[0], x, density=np.zeros_like(x)),
        TableState(h, LOGS[1], y, density=np.zeros_like(y)),
    )
    np.testing.assert_allclose(stat.mean, mean, atol=2e-6)
    np.testing.assert_allclose(stat.variance, np.var(influence), atol=2e-6)
    np.testing.assert_allclose(stat.error_of_mean, expected_error, atol=2e-6)
    np.testing.assert_allclose(stat.r_hat, expected_rhat, atol=2e-6)


def test_empty_batch_and_incompatible_hilbert_spaces_do_not_produce_an_overlap():
    h = levels()
    s = TableState(h, LOGS[0], [0, 1, 2])
    with pytest.raises(ValueError, match="nonempty"):
        fidelity_expect_and_grad_joint(s, TableState(h, LOGS[0], []))
    with pytest.raises(ValueError, match="Hilbert"):
        fidelity_expect_and_grad_joint(s, TableState(levels(2), LOGS[0][:2], [1, 0]))


@pytest.mark.jaxjit
@pytest.mark.parametrize("chains_i,chains_j", [(6, 9), (5, 8), (1, 2)])
def test_unequal_chain_lengths_only_split_at_common_independent_boundaries(
    chains_i, chains_j
):
    h = levels()
    rng = np.random.default_rng(42)
    x = rng.integers(3, size=(chains_i, 3))
    y = rng.integers(3, size=(chains_j, 2))
    stat, _ = fidelity_expect_and_grad_joint(
        TableState(h, LOGS[0], x, density=np.zeros_like(x)),
        TableState(h, LOGS[1], y, density=np.zeros_like(y)),
    )
    count = min(x.size, y.size)
    x, y = x.ravel()[:count], y.ravel()[:count]
    a, b = np.exp(LOGS[:2])
    num = (a[x].conj() * b[x] * b[y].conj() * a[y]).real
    den = abs(a[x]) ** 2 * abs(b[y]) ** 2
    mean = num.sum() / den.sum()
    centered = (num - mean * den) / den.sum()
    groups = [centered[pos : pos + 6].sum() for pos in range(0, count, 6)]
    expected_error = (
        np.linalg.norm(groups) if len(groups) > 1 else np.std(centered) * np.sqrt(count)
    )
    np.testing.assert_allclose(stat.mean, mean, atol=2e-6)
    np.testing.assert_allclose(stat.error_of_mean, expected_error, atol=2e-6)
    if len(groups) > 1:
        expected_tau = count * expected_error**2 / (2 * np.var(centered * count))
        np.testing.assert_allclose(stat.tau_int, expected_tau, atol=3e-6)
    assert np.isfinite(stat.r_hat) == (count == 18)
