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


"""Few-site Hermitian expectations with independent dense Born and derivative references."""

from functools import reduce

import jax.numpy as jnp
import numpy as np

from neuralqx.operator import ComputationalOperator
from neuralqx.operator import VertexSum
from neuralqx.utils.struct import field


class PauliTerm(ComputationalOperator):
    site: int = field(static=True)
    axis: str = field(static=True)

    @property
    def dtype(self):
        return jnp.complex64

    @property
    def is_hermitian(self):
        return True

    @property
    def adjoint(self):
        return self

    @property
    def max_conn_size(self):
        return 1

    def residual_output_support(self):
        from neuralqx.operator import ReciprocalSupport

        return ReciprocalSupport()

    def _get_conn_padded_kernel(self, x):
        label = x[self.site]
        z = 1 - 2 * label
        if self.axis == "Z":
            return x[None], jnp.asarray([z], dtype=self.dtype)
        y = x.at[self.site].set(1 - label)
        weight = -1j * z if self.axis == "Y" else 1.0
        return y[None], jnp.asarray([weight], dtype=self.dtype)


def spin_hamiltonian(space):
    pauli = {
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1, -1]),
    }
    terms = ((0, "X", 0.57), (1, "Y", -0.3), (2, "Z", 1.3), (space.size - 1, "X", 0.23))
    matrix = sum(
        w
        * reduce(
            np.kron, [pauli[axis] if i == s else np.eye(2) for i in range(space.size)]
        )
        for s, axis, w in terms
    )
    op = VertexSum(
        tuple(PauliTerm(space, site, axis) for site, axis, _ in terms),
        coefficients=tuple(w for _, _, w in terms),
        vertices=tuple(range(len(terms))),
    )
    return op, matrix
