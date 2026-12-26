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


"""Truncated boson algebra, Peierls phases, and number conservation in the native DSL."""

from itertools import product

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.operator import symbolic as s

from .reference import fock_space


@pytest.mark.installed_wheel
@pytest.mark.jaxjit
@pytest.mark.parametrize("cutoff", [1, 2, 4])
@pytest.mark.parametrize("optimized", [False, True])
def test_truncated_ladder_algebra_includes_the_upper_boundary(cutoff, optimized):
    h = fock_space(cutoff)
    n = s.source_index(0)
    # Row n of the annihilator connects to column n+1 with weight sqrt(n+1).
    lower = (
        s.SymbolicOperatorBuilder(h, "annihilation")
        .globally()
        .where(n < cutoff)
        .emit(s.shift(0, 1), matrix_element=(n + 1).sqrt())
        .compile(optimize_kernels=optimized)
    )
    annihilator = np.diag(np.sqrt(np.arange(1, cutoff + 1)), 1)
    np.testing.assert_allclose(lower.to_dense(), annihilator, rtol=3e-7)
    np.testing.assert_allclose(lower.adjoint.to_dense(), annihilator.T, rtol=3e-7)
    np.testing.assert_allclose(
        (lower.adjoint @ lower).to_dense(), np.diag(np.arange(cutoff + 1)), atol=5e-7
    )
    commutator = lower @ lower.adjoint - lower.adjoint @ lower
    expected = np.eye(cutoff + 1)
    expected[-1, -1] = -cutoff
    np.testing.assert_allclose(commutator.to_dense(), expected, atol=1e-6)
    x, w = jax.jit(lower.get_conn_padded)(jnp.array([[cutoff]], jnp.int32))
    np.testing.assert_array_equal(w, 0)
    np.testing.assert_array_equal(x, cutoff)


@pytest.mark.parametrize("cutoff,particles", [(1, 1), (2, 2), (3, 2), (3, 4)])
@pytest.mark.parametrize("optimized", [False, True])
@pytest.mark.parametrize("phase", [0.0, 0.61])
def test_two_mode_bose_hubbard_in_a_number_sector(cutoff, particles, optimized, phase):
    h = fock_space(cutoff, N=2, n_particles=particles)
    n, m = s.source_index(0), s.source_index(1)
    hopping = 0.7 * np.exp(1j * phase)
    builder = s.SymbolicOperatorBuilder(h, "two-mode Hubbard", hermitian=True)
    builder.globally().emit(matrix_element=0.45 * (n * (n - 1) + m * (m - 1)))
    builder.globally().where((n > 0) & (m < cutoff)).emit(
        s.hop(0, 1), matrix_element=-hopping * (n * (m + 1)).sqrt()
    )
    builder.globally().where((m > 0) & (n < cutoff)).emit(
        s.hop(1, 0), matrix_element=-hopping.conjugate() * ((n + 1) * m).sqrt()
    )
    op = builder.compile(optimize_kernels=optimized)
    # Construct the unrestricted Hamiltonian by tensor products, then compress
    # to the charge sector in lexicographic occupation order.
    dim = cutoff + 1
    a = np.diag(np.sqrt(np.arange(1, dim)), 1)
    onsite = np.diag(np.arange(dim) * (np.arange(dim) - 1))
    kinetic = np.kron(a.T, a)
    full = (
        0.45 * (np.kron(onsite, np.eye(dim)) + np.kron(np.eye(dim), onsite))
        - hopping * kinetic
        - hopping.conjugate() * kinetic.T
    )
    states = np.array(list(product(range(dim), repeat=2)))
    ix = np.flatnonzero(states.sum(axis=1) == particles)
    expected = full[np.ix_(ix, ix)]
    np.testing.assert_allclose(op.to_dense(), expected, atol=9e-7)
    np.testing.assert_allclose(op.to_sparse().todense(), expected, atol=9e-7)
    actual_spectrum = np.linalg.eigvalsh(op.to_dense())
    # A two-site link phase is a pure gauge and leaves all energies invariant.
    real_full = 0.45 * (
        np.kron(onsite, np.eye(dim)) + np.kron(np.eye(dim), onsite)
    ) - 0.7 * (kinetic + kinetic.T)
    np.testing.assert_allclose(
        actual_spectrum, np.linalg.eigvalsh(real_full[np.ix_(ix, ix)]), atol=1e-6
    )
