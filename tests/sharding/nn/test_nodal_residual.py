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


"""The default squared estimator must include norm transported onto a wavefunction node."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.nn.projectors import NonVacuum
from neuralqx.sampler import ImportanceSampling
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.physics import PauliTerm
from tests.nn.projections import Reversal
from tests.nn.reference import basis
from tests.nn.reference import make_model
from tests.samplers.reference import levels

from .expectations import mode_context

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


@pytest.mark.parametrize(
    "mode", [(True, False, False), (False, False, True), (True, True, True)]
)
@pytest.mark.parametrize("row", [False, True], ids=["remove-vacuum", "odd-reversal"])
def test_unitary_flip_transports_norm_onto_excluded_states(mode, row):
    h = levels(2, 4)
    n = jax.device_count()
    x = basis(4)
    with mode_context(mode) as parts:
        proj = Reversal(parity=-1) if row else NonVacuum()
        model = proj(make_model("mlp", width=max(4, parts)))
        v = VariationalState(
            MetropolisLocal(
                h,
                n_chains=n,
                importance_sampling=ImportanceSampling(exponent=1.0, adaptive=False),
            ),
            model,
            n_samples=n * len(x),
            seed=71,
        )
        rows = place_sample_batch(
            jnp.asarray(np.stack([np.roll(x, 3 * i, axis=0) for i in range(n)]))
        )
        v.set_samples(rows, log_density=jnp.zeros_like(rows[..., 0], dtype=jnp.float32))
        op = PauliTerm(h, 0, "X")
        psi = np.exp(np.asarray(v.log_value(x)))
        # X permutes the basis. Some nonzero mass reaches an initially empty
        # row, so discarding contributions there would change the norm.
        assert np.any((psi == 0) & (abs(psi[np.arange(len(x)) ^ 8]) > 0))
        stats, g = v.expect_and_grad(op.squared())
        np.testing.assert_allclose(stats.mean, 1, atol=5e-6)
        for leaf in jax.tree.leaves(g):
            # Odd reversal subtracts nearly equal amplitudes. The normalized
            # float32 gradient then depends on the order of the shard reductions.
            atol = 3e-5 if row and leaf.dtype == jnp.float32 else 1.5e-5
            np.testing.assert_allclose(leaf, 0, rtol=0, atol=atol)
