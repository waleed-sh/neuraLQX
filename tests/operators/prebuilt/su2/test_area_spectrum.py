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


"""The area is the sum of puncture Casimirs on the invariant basis."""

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from neuralqx.hilbert import SU2Hilbert
from neuralqx.operator.prebuilt.su2 import AreaOperator

from .reference import triangle_graph


@pytest.mark.installed_wheel
@pytest.mark.jaxjit
@pytest.mark.parametrize("punctures", [(), (0,), (0, 2), (1, 1, 2)])
@pytest.mark.parametrize("power", [1, 2])
@pytest.mark.parametrize("scale", [1.0, 2.5])
def test_punctures_add_before_the_total_area_is_squared(punctures, power, scale):
    h = SU2Hilbert(triangle_graph(), two_j_max=4, exact=True)
    operator = AreaOperator(h, punctures, area_scale=scale, power=power)
    states = np.asarray(h.all_states())
    spins = states[:, list(punctures)] / 2
    eigenvalues = (scale * np.sqrt(spins * (spins + 1)).sum(axis=-1)) ** power
    x, m = jax.jit(lambda action, rows: action.get_conn_padded(rows))(
        operator, jnp.asarray(states)
    )
    np.testing.assert_array_equal(x[:, 0], states)
    np.testing.assert_allclose(m[:, 0], eigenvalues, rtol=3e-7)
    np.testing.assert_allclose(operator.to_dense(), np.diag(eigenvalues), rtol=3e-7)
    assert (
        operator.is_hermitian and operator.is_diagonal and operator.adjoint is operator
    )


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"power": True}, ValueError),
        ({"power": 3}, ValueError),
        ({"area_scale": 0}, ValueError),
        ({"area_scale": np.inf}, ValueError),
        ({"surface": (False,)}, TypeError),
    ],
)
def test_nonphysical_measurements_are_rejected(kwargs, error):
    h = SU2Hilbert(triangle_graph(), two_j_max=1)
    with pytest.raises(error):
        AreaOperator(h, **{"surface": (0,), **kwargs})
