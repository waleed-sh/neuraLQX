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


"""Finite Markov chain references built from explicit proposal laws."""

from itertools import product

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.sampler import MetropolisSamplerState
from neuralqx.sampler.metropolis.kernel import metropolis_sweep


def path_graph(n):
    return Graph([((i, 0, 0), (i + 1, 0, 0)) for i in range(n)], is_planar=True)


def levels(n=3, sites=1):
    return HomogeneousDiscreteHilbert(path_graph(sites), LocalRange(0, 1, n))


def log_model(parameters, states):
    return states @ parameters


def metropolis_matrix(proposal, mass):
    """Metropolis flows are the smaller of the two proposed equilibrium flows."""
    measure = np.asarray(mass)
    flow = measure[:, None] * proposal
    accepted = np.minimum(flow, flow.T) / measure[:, None]
    diagonal = np.diag_indices_from(accepted)
    accepted[diagonal] += 1 - accepted.sum(axis=1)
    return accepted


def table_indices(rows, basis):
    values, inverse = np.unique(np.asarray(rows), axis=0, return_inverse=True)
    lookup = {tuple(x): i for i, x in enumerate(np.asarray(basis))}
    assert all(tuple(x) in lookup for x in values), f"Proposal outside basis: {values}"
    return np.array([lookup[tuple(x)] for x in values])[inverse.reshape(-1)]


def assert_frequencies(counts, n, probability):
    """Independent replicates have binomial marginals, including exact structural zeros."""
    p = np.asarray(probability)
    np.testing.assert_array_equal(np.asarray(counts)[p == 0], 0)
    np.testing.assert_array_equal(np.asarray(counts)[p == 1], n)
    error = np.abs(np.asarray(counts) - n * p)
    allowance = 7 * np.sqrt(n * p * np.maximum(0, 1 - p)) + 2
    assert np.all(error <= allowance), (counts, n * p, allowance)


def check_kernel(
    sampler, basis, proposal, *, parameters, replicates=4096, seed=111, components=None
):
    """Check proposed and accepted transitions from every source independently."""
    basis = np.asarray(basis)
    n = len(basis)
    sources = np.repeat(np.arange(n), replicates)
    sigma = jnp.asarray(basis[sources], dtype=sampler.dtype)
    key1, key2 = jax.random.split(jax.random.key(seed))
    state = MetropolisSamplerState(
        sigma=sigma,
        rng=key2,
        log_prob=sampler.log_probability(log_model, parameters, sigma),
    )
    proposed, correction = jax.jit(
        lambda k, x: sampler.rule.transition(
            sampler, log_model, parameters, state, k, x
        )
    )(key1, sigma)
    dest = table_indices(proposed, basis)
    observed = np.bincount(n * sources + dest, minlength=n * n).reshape(n, n)
    assert_frequencies(observed, replicates, proposal)
    changed = dest != sources
    if correction is None:
        np.testing.assert_allclose(proposal, proposal.T, atol=1e-12)
    elif changed.any() and components is None:
        i, j = sources[changed], dest[changed]
        np.testing.assert_allclose(
            np.asarray(correction)[changed],
            np.log(proposal[j, i] / proposal[i, j]),
            atol=2e-6,
        )
    mass = np.exp(float(sampler.machine_pow) * np.real(basis @ np.asarray(parameters)))
    mass /= mass.sum()
    if components is None:
        kernel = metropolis_matrix(proposal, mass)
    else:
        # A family chosen independently of the state has its own Hastings
        # ratio. Combining proposal laws before acceptance would bias the chain.
        kernel = sum(weight * metropolis_matrix(q, mass) for weight, q in components)
        i, j = sources[changed], dest[changed]
        possible = np.zeros(len(i), dtype=bool)
        for weight, q in components:
            mask = (q[i, j] > 0) & (q[j, i] > 0)
            if weight and np.any(mask):
                possible[mask] |= np.isclose(
                    np.asarray(correction)[changed][mask],
                    np.log(q[j[mask], i[mask]] / q[i[mask], j[mask]]),
                    atol=3e-6,
                )
        assert np.all(possible)
    next_state = jax.jit(lambda s: metropolis_sweep(sampler, log_model, parameters, s))(
        state
    )
    dest = table_indices(next_state.sigma, basis)
    observed = np.bincount(n * sources + dest, minlength=n * n).reshape(n, n)
    assert_frequencies(observed, replicates, kernel)
    np.testing.assert_allclose(mass @ kernel, mass, atol=1e-12)
    np.testing.assert_allclose(
        mass[:, None] * kernel, (mass[:, None] * kernel).T, atol=1e-12
    )
    np.testing.assert_allclose(
        next_state.log_prob,
        np.log(mass[dest])
        - np.log(mass[0])
        + float(sampler.machine_pow) * np.real(basis[0] @ np.asarray(parameters)),
        atol=3e-6,
    )


def single_site_proposal(domains, kind, allowed=lambda row: True):
    basis = [row for row in product(*domains) if allowed(row)]
    positions = {row: i for i, row in enumerate(basis)}
    q = np.zeros((len(basis), len(basis)))
    for i, row in enumerate(basis):
        for site, values in enumerate(domains):
            old = values.index(row[site])
            indices = [
                k
                for k in range(len(values))
                if k != old and (kind == "local" or abs(k - old) == 1)
            ] or [old]
            for k in indices:
                new = (*row[:site], values[k], *row[site + 1 :])
                q[i, positions.get(new, i)] += 1 / (len(domains) * len(indices))
    return np.asarray(basis), q


def exchange_matrix(basis, clusters, weights):
    lookup = {tuple(x): i for i, x in enumerate(basis)}
    proposal = np.zeros((len(basis), len(basis)))
    for i, x in enumerate(basis):
        for (a, b), weight in zip(clusters, weights, strict=True):
            if x[a] != x[b]:
                y = x.copy()
                y[a], y[b] = x[b], x[a]
                proposal[i, lookup[tuple(y)]] += weight
        if proposal[i].sum() == 0:
            proposal[i, i] = 1
        proposal[i] /= proposal[i].sum()
    return proposal


def log_table_values(logs, x):
    return logs[x[..., 0]]
