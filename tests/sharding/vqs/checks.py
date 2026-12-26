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


"""Use a single dense reference on local meshes and actual process boundaries."""

import numpy as np

import jax
from neuralqx.operator import PenaltyCost
from tests.driver.reference import check_owned
from tests.operators.reference import C
from tests.vqs.reference import FEATURES
from tests.vqs.reference import check_estimate
from tests.vqs.reference import check_forces
from tests.vqs.reference import mixed_log
from tests.vqs.reference import state_and_batch
from tests.vqs.reference import wave


def check_layout(width, importance, kinds, *, stream):
    case = state_and_batch(
        importance=importance, chains=jax.device_count(), width=width, log_shift=16.0
    )
    if width > 1:
        assert not case[0].parameters["table"].sharding.is_fully_replicated
    options = dict(
        operator_streaming=stream, operator_streaming_chunk_size=2, chunk_size=5
    )
    for kind in kinds:
        check_estimate(case, kind, importance=importance, **options)
        if kind in ("hermitian-sequence", "nested"):
            check_forces(case, kind, **options)
    if "hermitian-sequence" in kinds:
        check_estimate(case, "complex-scaled-square", importance=importance, **options)
        zero = PenaltyCost(case[1][2], 0.0)
        stats, force = case[0].expect_and_forces(zero, **options)
        check_owned(stats.variance, 0)
        check_owned(stats.r_hat, np.nan)
        for leaf in force.values():
            check_owned(leaf, np.zeros(leaf.shape))
        _check_real_output(width, importance, options)


def real_log(params, x):
    return mixed_log(params, x).real


def check_tempered(width):
    case = state_and_batch(chains=jax.device_count(), width=width, power=1.25)
    for kind in (
        "hermitian-sequence",
        "adjoint-sequence",
        "separate-squares",
        "nested",
    ):
        check_estimate(
            case,
            kind,
            importance=False,
            power=1.25,
            covariance=False,
            chunk_size=5,
            operator_streaming=True,
            operator_streaming_chunk_size=2,
        )


def _check_real_output(width, importance, options):
    state, (_, _, c), p, _ = state_and_batch(
        importance=importance, chains=jax.device_count(), width=width, model=real_log
    )
    psi = abs(wave(p))
    mean = np.vdot(psi, C @ psi) / np.dot(psi, psi)
    centered = psi * (C @ psi - mean * psi) / np.dot(psi, psi)
    stats, forces = state.expect_and_forces(c, **options)
    _, gradient = state.expect_and_grad(c, **options)
    check_owned(stats.mean, mean)
    field = FEATURES.real @ centered
    table = np.repeat(1.25 * centered.real[:, None], width, axis=1)
    check_owned(forces["field"], field)
    check_owned(forces["table"], table)
    check_owned(gradient["field"], 2 * field.real)
    check_owned(gradient["table"], 2 * table)
