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


"""Enumerated joint wavefunctions, pairwise-independent batches and a dense VMC objective."""

from itertools import combinations

import jax.numpy as jnp
import numpy as np
import optax

from neuralqx.driver import VMC
from neuralqx.driver import MultiVMCDriver
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.operator import VertexSum
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.operators.reference import A
from tests.operators.reference import C
from tests.operators.reference import matrices

LOGS = np.array(
    [
        [0.24 + 0.3j, -0.5 + 0.8j, 0.1 - 0.6j],
        [-0.12 + 0.7j, 0.23 - 0.4j, -0.5 + 0.15j],
        [0.5 - 0.3j, 0.03 + 1.4j, -0.13 - 0.6j],
    ]
)


def energy(logs, matrix):
    psi = np.exp(logs)
    return (np.vdot(psi, matrix @ psi) / np.vdot(psi, psi)).real


def fidelity(left, right):
    a, b = np.exp(left), np.exp(right)
    return abs(np.vdot(a, b)) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real)


def objective(rows, matrix, strength):
    return sum(energy(row, matrix) for row in rows) + strength * sum(
        fidelity(a, b) for a, b in combinations(rows, 2)
    )


def physical_gradient(function, argument):
    """Real- and imaginary-coordinate central differences, evaluated in NumPy complex128."""
    z = np.asarray(argument, dtype=np.complex128)
    result = np.empty_like(z)
    for index in np.ndindex(z.shape):
        step = np.zeros_like(z)
        step[index] = 2e-5
        dx = (function(z + step) - function(z - step)) / 4e-5
        dy = (function(z + 1j * step) - function(z - 1j * step)) / 4e-5
        result[index] = dx + 1j * dy
    return result


def table_log(params, x):
    return params["table"][x[..., 0].astype(jnp.int32)].sum(axis=-1)


def real_amplitude_and_phase(params, x):
    labels = x[..., 0].astype(jnp.int32)
    return params["amplitude"][labels].sum(-1) + 1j * params["phase"] * labels**2


def make_driver(indices, strength, *, width=1, chains=1, importance=True, multi=True):
    a, _, c = matrices()
    h = a.hilbert
    op = VertexSum(
        (c, a, a.adjoint), coefficients=(0.6, 0.25j, -0.25j), vertices=(1, 2, 3)
    )
    matrix = 0.6 * C + 0.25j * (A - A.conj().T)
    states = []
    for index in indices:
        table = np.repeat(LOGS[index, :, None] / width, width, axis=1)
        sampler = MetropolisLocal(
            h,
            n_chains=chains,
            importance_sampling=(
                ImportanceSampling(exponent=1.0, adaptive=False) if importance else None
            ),
        )
        states.append(
            VariationalState(
                sampler,
                apply_fn=table_log,
                parameters={"table": jnp.asarray(table)},
                n_samples=chains * (9 if importance else 128),
                seed=31 + index,
                n_discard_per_chain=3,
            )
        )
    optimizer = optax.sgd(0.02, momentum=0.6)
    if multi:
        driver = MultiVMCDriver(
            op, optimizer, variational_states=states, orthogonality_strength=strength
        )
    else:
        driver = VMC(op, optimizer, variational_state=states[0])
    return driver, states, matrix


def install_pair_grid(states, chains):
    # Every pair traverses the complete Cartesian product with equal weight.
    # Roll each chain separately so local shards see different sequences.
    x, y = np.indices((3, 3))
    columns = (x.ravel(), y.ravel(), ((x + y) % 3).ravel())
    for state, column in zip(states, columns[: len(states)], strict=True):
        labels = np.stack([np.roll(column, chain) for chain in range(chains)])
        batch = place_sample_batch(jnp.asarray(labels[..., None], dtype=jnp.int32))
        state.set_samples(
            batch, log_density=jnp.zeros_like(batch[..., 0], dtype=jnp.float32)
        )


def check_owned(actual, reference, *, atol=1e-5):
    reference = np.asarray(reference)
    assert actual.shape == reference.shape
    for part in actual.addressable_shards:
        np.testing.assert_allclose(
            part.data, reference[part.index], atol=atol, rtol=2e-5
        )


def check_joint_steps(
    indices=(0, 1, 2), strength=0.75, *, width=1, chains=1, steps=2, multi=True
):
    driver, states, matrix = make_driver(
        indices, strength, width=width, chains=chains, multi=multi
    )
    tables = np.repeat(LOGS[list(indices), :, None] / width, width, axis=2)
    velocity = np.zeros_like(tables)
    for _ in range(steps):
        install_pair_grid(states, chains)
        for state in states:
            if width > 1:
                assert not state.parameters["table"].sharding.is_fully_replicated
        stats, updates = driver.compute_loss_and_update()
        rows = tables.sum(-1)
        energies = np.array([energy(row, matrix) for row in rows])
        np.testing.assert_allclose(stats.mean, energies.sum(), atol=1e-5)
        if multi:
            pairs = dict(driver._last_overlaps)
            expected_pairs = list(combinations(range(len(rows)), 2)) if strength else []
            assert set(pairs) == set(expected_pairs)
            for i, j in expected_pairs:
                np.testing.assert_allclose(
                    pairs[i, j].mean, fidelity(rows[i], rows[j]), atol=2e-6
                )
            np.testing.assert_allclose(
                [s.mean for s in driver._last_energies], energies, atol=1e-5
            )
        gradient = physical_gradient(lambda z: objective(z, matrix, strength), rows)
        target = np.broadcast_to(gradient[..., None], tables.shape)
        for update, ref in zip(updates if multi else [updates], target, strict=True):
            check_owned(update["table"], ref)
        velocity = 0.6 * velocity + target
        tables = tables - 0.02 * velocity
        driver.update_parameters(updates)
        for state, ref in zip(states, tables, strict=True):
            check_owned(state.parameters["table"], ref)
    return driver


def check_heterogeneous_step(*, width=1, chains=1):
    template, states, matrix = make_driver((0, 1), 0.9, width=width, chains=chains)
    first = states[0]
    rows = LOGS[:2].copy()
    phase = 0.23
    phase_direction = np.arange(3) ** 2
    rows[0].imag = phase * phase_direction
    amplitude = np.repeat(rows[0, :, None].real / width, width, axis=1)
    states[0] = VariationalState(
        first.sampler,
        apply_fn=real_amplitude_and_phase,
        parameters={"amplitude": jnp.asarray(amplitude), "phase": jnp.asarray(phase)},
        seed=51,
        n_samples=chains * 9,
    )
    d = MultiVMCDriver(
        template.hamiltonian,
        template.optimizer,
        variational_states=states,
        orthogonality_strength=0.9,
    )
    install_pair_grid(states, chains)
    _, (real, complex_) = d.compute_loss_and_update()
    g = physical_gradient(lambda z: objective(z, matrix, 0.9), rows)
    assert set(real) == {"amplitude", "phase"} and set(complex_) == {"table"}
    assert not jnp.iscomplexobj(real["amplitude"]) and jnp.iscomplexobj(
        complex_["table"]
    )
    check_owned(real["amplitude"], np.broadcast_to(g[0, :, None].real, amplitude.shape))
    check_owned(real["phase"], np.dot(g[0].imag, phase_direction))
    check_owned(complex_["table"], np.broadcast_to(g[1, :, None], amplitude.shape))
