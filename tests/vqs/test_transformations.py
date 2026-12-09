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


"""Check the same physical estimator both with and without compiled kernels."""

import jax.numpy as jnp
import pytest

import jax
from tests.operators.reference import A

from .reference import check_estimate
from .reference import check_owned
from .reference import state_and_batch
from .reference import wave

pytestmark = pytest.mark.jaxjit


@pytest.mark.parametrize("importance", [False, True])
def test_eager_and_compiled_paths_share_the_normalized_square_and_penalty_objective(
    importance,
):
    case = state_and_batch(importance=importance)
    for disable in (True, False):
        with jax.disable_jit(disable):
            check_estimate(case, "inverse-square", importance=importance, chunk_size=4)


def test_outer_jit_can_vmap_local_estimator_over_independent_sample_batches():
    state, (a, _, _), p, _ = state_and_batch()
    labels = jnp.array([[0, 2, 2], [1, 1, 0]])

    def rows(x):
        return state.local_estimators(a, samples=x, chunk_size=2).data

    actual = jax.jit(jax.vmap(rows))(labels[..., None])
    psi = wave(p)
    check_owned(actual, ((A @ psi) / psi)[labels])
