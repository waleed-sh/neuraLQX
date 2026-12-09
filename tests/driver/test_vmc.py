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


"""Check individual and joint optimization against the same physical energy functional."""

from itertools import combinations

import numpy as np
import optax
import pytest

from neuralqx.driver import VMC
from neuralqx.driver import MultiStateVMC
from neuralqx.driver import MultiVMCDriver
from tests.operators.reference import MatrixRows
from tests.operators.reference import levels

from .reference import LOGS
from .reference import check_heterogeneous_step
from .reference import check_joint_steps
from .reference import energy
from .reference import fidelity
from .reference import make_driver


@pytest.mark.jaxjit
@pytest.mark.parametrize(
    "indices,strength",
    [
        ((0,), 0.0),
        ((2,), 7.0),
        ((1, 0), 0.0),
        ((0, 1), 0.75),
        ((0, 1, 2), 0.75),
        ((2, 0, 1), 1.6),
    ],
)
def test_every_joint_gradient_and_momentum_update_matches_the_dense_objective(
    indices, strength
):
    check_joint_steps(indices, strength)


@pytest.mark.jaxjit
def test_single_vmc_matches_dense_energy_gradients_and_momentum():
    check_joint_steps((1,), 0.0, multi=False)


@pytest.mark.jaxjit
def test_joint_gradient_respects_each_networks_coordinate_system():
    check_heterogeneous_step()


@pytest.mark.jaxjit
def test_live_independent_markov_chains_track_each_born_energy_and_overlap():
    driver, states, matrix = make_driver((0, 1, 2), 0.75, chains=24, importance=False)
    initial = [np.asarray(state.parameters["table"]).copy() for state in states]
    history = driver.run(2, obs={"H": driver.hamiltonian})
    assert driver.step_count == len(history) == 2 and driver.states == tuple(states)
    assert driver.energy is driver.loss_stats and MultiStateVMC is MultiVMCDriver
    assert "n_states=3" in repr(driver)
    record = history[0]
    for i, row in enumerate(LOGS):
        stat = record[f"Constraint/state_{i}"]
        assert 0 < stat.error_of_mean < 0.06
        np.testing.assert_allclose(
            stat.mean.real, energy(row, matrix), atol=6 * float(stat.error_of_mean)
        )
        np.testing.assert_allclose(record["H"][i].mean, stat.mean, atol=2e-6)
        assert not np.array_equal(states[i].parameters["table"], initial[i])
    for i, j in combinations(range(3), 2):
        overlap = record[f"orthogonality/{i}_{j}"]
        assert 0 < overlap.error_of_mean < 0.06
        np.testing.assert_allclose(
            overlap.mean,
            fidelity(LOGS[i], LOGS[j]),
            atol=6 * float(overlap.error_of_mean),
        )
    assert "wallclock" in record
    assert driver.estimate() == {}


def test_constructor_rejects_empty_or_incompatible_state_sets():
    driver, states, _ = make_driver((0,), 0.3)
    with pytest.raises(ValueError, match="at least one"):
        MultiVMCDriver(driver.hamiltonian, optax.sgd(0.1), variational_states=[])
    wrong = MatrixRows(levels(2), np.eye(2), hermitian=True)
    for constructor, kwargs in [
        (VMC, {"variational_state": states[0]}),
        (MultiVMCDriver, {"variational_states": states}),
    ]:
        with pytest.raises(ValueError, match="Hilbert"):
            constructor(wrong, optax.sgd(0.1), **kwargs)
