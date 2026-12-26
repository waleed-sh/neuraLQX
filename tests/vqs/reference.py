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


"""Finite wavefunctions and dense actions independent of the VQS estimators."""

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.operator import InverseExpectationCost
from neuralqx.operator import PenaltyCost
from neuralqx.operator import SumOfSquares
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.driver.reference import physical_gradient
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import C
from tests.operators.reference import matrices

FEATURES = np.array([0.6 - 0.3j, -0.5 + 0.9j, 0.2 + 0.7j])
BORN_COUNTS = np.array([1, 2, 3])
PROPOSAL_COUNTS = np.array([3, 1, 2])


def check_owned(actual, expected, *, atol=None):
    """Check all addressable slices by global index with precision-specific tolerances."""
    expected = np.asarray(expected)
    assert actual.shape == expected.shape
    if atol is None:
        atol = 2e-9 if jax.config.x64_enabled else 1e-5
    rtol = 3e-9 if jax.config.x64_enabled else 2e-5
    for part in actual.addressable_shards:
        np.testing.assert_allclose(
            part.data, expected[part.index], atol=atol, rtol=rtol
        )


def mixed_log(params, x):
    labels = x[..., 0].astype(jnp.int32)
    table = params["table"][labels].sum(-1)
    return (
        table + 0.25 * jnp.conj(table) + params["field"] * jnp.asarray(FEATURES)[labels]
    )


def wave(params):
    table = params["table"].sum(-1)
    return np.exp(table + 0.25 * table.conj() + params["field"] * FEATURES)


def state_and_batch(
    *, importance=False, chains=1, width=1, power=2.0, log_shift=0.0, model=mixed_log
):
    a, b, c = matrices()
    counts = PROPOSAL_COUNTS if importance else BORN_COUNTS
    # Without density correction, the estimator samples |psi|**power.
    logs = np.log(BORN_COUNTS) / (2 if importance else power) + 1j * np.array(
        [0.7, -0.4, 0.35]
    )
    field = 0.13
    base = logs - field * FEATURES
    z = base.real / 1.25 + 1j * base.imag / 0.75
    p = {
        "field": np.array(field),
        "table": np.repeat(z[:, None] / width, width, axis=1),
    }
    sampler = MetropolisLocal(
        a.hilbert,
        n_chains=chains,
        machine_pow=2.0 if importance else power,
        importance_sampling=(
            ImportanceSampling(exponent=power, adaptive=False) if importance else None
        ),
    )
    state = VariationalState(
        sampler,
        apply_fn=model,
        parameters=jax.tree.map(jnp.asarray, p),
        n_samples=chains * sum(counts),
        seed=49,
    )
    # Group equal rows. Each global slice has different populations, so dividing
    # by a rank-local norm, or averaging local covariances, changes the answer.
    labels = np.repeat(np.arange(3, dtype=np.int32), counts * chains).reshape(
        chains, -1
    )
    batch = place_sample_batch(jnp.asarray(labels[..., None]))
    if importance:
        density = np.log(counts)[labels] + log_shift
        state.set_samples(batch, log_density=place_sample_batch(jnp.asarray(density)))
    else:
        state.samples = batch
    return state, (a, b, c), p, labels


def inverse(m):
    return 1.7 / (0.6 + m.real + 0.025) ** 2


def inverse_slope(m):
    return -3.4 / (0.6 + m.real + 0.025) ** 3


def cost(op):
    return InverseExpectationCost(op, factor=1.7, alpha=0.6, eps=0.025)


def observable(kind, ops):
    a, b, c = ops
    operators = {
        "hermitian": lambda: c,
        "hermitian-sequence": lambda: (c, -0.25 * c),
        "nonhermitian": lambda: a,
        "adjoint-sequence": lambda: (a, 0.5j * b),
        "square": a.squared,
        "coherent-square": lambda: (a + 0.75j * b).squared(),
        "separate-squares": lambda: SumOfSquares((a, b)),
        "inverse": lambda: cost(c),
        "nested": lambda: cost(cost(c)),
        "inverse-square": lambda: cost(a.squared()),
        "linear-complex": lambda: PenaltyCost(a, 0.5j),
        "complex-scaled-square": lambda: PenaltyCost(a.squared(), 0.5j),
        "mixed-actions": lambda: ((a.squared(),), b),
        "penalty-sequence": lambda: (cost(c), a.squared(), PenaltyCost(b, -0.25)),
    }
    return operators[kind]()


def row_values(kind, psi, law):
    """NumPy per-row values, including the influence of a global penalty."""
    ca, cb, cc = [(matrix @ psi) / psi for matrix in (A, B, C)]
    mixed = (A + 0.75j * B) @ psi / psi

    def penalize(rows):
        mean = law @ rows
        return inverse(mean) + inverse_slope(mean) * (rows - mean)

    if kind == "hermitian":
        return cc
    if kind == "hermitian-sequence":
        return 0.75 * cc
    if kind == "nonhermitian":
        return ca
    if kind == "adjoint-sequence":
        return ca + 0.5j * cb
    if kind == "square":
        return abs(ca) ** 2
    if kind == "coherent-square":
        return abs(mixed) ** 2
    if kind == "separate-squares":
        return abs(ca) ** 2 + abs(cb) ** 2
    if kind == "inverse":
        return penalize(cc)
    if kind == "nested":
        return penalize(penalize(cc))
    if kind == "inverse-square":
        return penalize(abs(ca) ** 2)
    if kind == "linear-complex":
        return 0.5j * ca
    if kind == "complex-scaled-square":
        return 0.5j * abs(ca) ** 2
    if kind == "mixed-actions":
        return abs(ca) ** 2 + cb
    if kind == "penalty-sequence":
        return penalize(cc) + abs(ca) ** 2 - 0.25 * cb
    raise ValueError(kind)


def reference(kind, p, *, power):
    psi = wave(p)
    prob = abs(psi) ** power
    prob /= prob.sum()
    local = row_values(kind, psi, prob)
    return local, prob @ local


def check_estimate(case, kind, *, importance, power=2.0, covariance=None, **options):
    state, ops, p, labels = case
    target_power = 2 if importance else power
    op = observable(kind, ops)
    local, mean = reference(kind, p, power=target_power)
    atol = 2e-8 if jax.config.x64_enabled else 2e-5
    estimates = state.local_estimators(op, **options)
    weights = (
        abs(wave(p)[labels]) ** 2 / PROPOSAL_COUNTS[labels]
        if importance
        else np.ones(labels.shape)
    )
    weights /= weights.sum()
    if importance:
        check_owned(estimates.weights, weights, atol=atol)
        check_owned(state.sample_weights, weights, atol=atol)
        check_owned(state.sampling_ess, 1 / np.sum(weights**2), atol=atol)
    influence = labels.size * weights * (local[labels] - mean)
    check_owned(estimates.data, labels.size * weights * local[labels], atol=atol)
    stats, gradient = state.expect_and_grad(op, use_covariance=covariance, **options)
    for result in (estimates.to_stats(), state.expect(op, **options), stats):
        check_owned(result.mean, mean, atol=atol)
        check_owned(result.variance, np.mean(abs(influence) ** 2), atol=atol)
        assert int(result.n_samples) == labels.size

    def energy(q):
        return reference(kind, q, power=target_power)[1]

    dz = physical_gradient(lambda t: energy(dict(p, table=t)), p["table"])
    h = 2e-5
    dr = (
        energy(dict(p, field=p["field"] + h)) - energy(dict(p, field=p["field"] - h))
    ) / (2 * h)
    assert gradient.keys() == p.keys()
    check_owned(gradient["table"], dz, atol=atol)
    check_owned(gradient["field"], dr, atol=atol)


def check_forces(case, kind, **options):
    state, ops, p, _ = case
    op = observable(kind, ops)
    local, mean = reference(kind, p, power=2)
    stats, force = state.expect_and_forces(op, **options)
    psi = wave(p)
    mass = abs(psi) ** 2 / np.sum(abs(psi) ** 2)
    centered = mass * (local - mean)
    check_owned(stats.mean, mean)
    # A real parameter still has a complex logarithmic derivative. For a
    # complex leaf the optimizer packs the two real coordinate forces.
    check_owned(force["field"], np.vdot(FEATURES, centered))
    cartesian = 1.25 * centered.real + 0.75j * centered.imag
    check_owned(
        force["table"], np.repeat(cartesian[:, None], p["table"].shape[1], axis=1)
    )
