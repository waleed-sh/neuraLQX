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


"""Native Hilbert spaces and independent references for migrated tests."""

import itertools

import jax.numpy as jnp
import numpy as np

import jax
from neuralqx.graph import Graph
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HomogeneousDiscreteHilbert
from neuralqx.hilbert import LocalRange
from neuralqx.hilbert.constraint import CallableDiscreteConstraint
from neuralqx.operator import ComputationalOperator
from neuralqx.utils.struct import field


def site_graph(count):
    return Graph(
        [((2 * i, 0, 0), (2 * i + 1, 0, 0)) for i in range(count)], is_planar=True
    )


def static_range(*, start, step, length, dtype=np.int64):
    return LocalRange(start, step, length, dtype=dtype)


def homogeneous_space(local_states, N=1, constraint=None):
    if not isinstance(local_states, LocalRange):
        local_states = ExplicitLocalSpace(tuple(local_states))
    return HomogeneousDiscreteHilbert(
        site_graph(N), local_states, constraint=constraint
    )


def spin_space(s, N):
    return homogeneous_space(LocalRange(-int(2 * s), 2, int(2 * s) + 1), N)


def fock_space(n_max, N=1, n_particles=None):
    space = homogeneous_space(LocalRange(0, 1, n_max + 1), N)
    if n_particles is None:
        return space
    constraint = CallableDiscreteConstraint(
        lambda x: jnp.sum(x, axis=-1) == n_particles,
        hash_key=("fixed_total", n_particles),
    )
    return ExactConstrainedSpace(space.graph, space.local_space, constraint=constraint)


class ExactConstrainedSpace(HomogeneousDiscreteHilbert):
    """Small exact constrained fixture with the native Hilbert space contract."""

    def all_states(self, *, max_states=1000000):
        if self.unconstrained_dimension > max_states:
            raise ValueError("test basis exceeds max_states")
        rows = jnp.asarray(
            list(
                itertools.product(*[s.all_values().tolist() for s in self.local_spaces])
            ),
            dtype=self.dtype,
        )
        return rows[self.is_valid(rows)]

    @property
    def is_indexable(self):
        return self.unconstrained_dimension <= 1000000

    @property
    def dimension(self):
        return len(self.all_states())

    def numbers_to_states(self, numbers):
        return self.all_states()[numbers]

    def states_to_numbers(self, states, *, validate=False):
        return jnp.argmax(
            jnp.all(jnp.asarray(states)[..., None, :] == self.all_states(), axis=-1),
            axis=-1,
        )

    def random_state(self, key, size=None, **kwargs):
        shape = (
            () if size is None else ((size,) if isinstance(size, int) else tuple(size))
        )
        if not self.is_indexable:
            # Constructive fixed-particle sampling for large binary fixtures.
            total = self.constraint.hash_key[1]
            ranks = jnp.argsort(jax.random.uniform(key, (*shape, self.size)), axis=-1)
            return (ranks < total).astype(self.dtype)
        return self.numbers_to_states(jax.random.randint(key, shape, 0, self.dimension))


class PauliX(ComputationalOperator):
    site: int = field(static=True)

    dtype = property(lambda self: np.dtype(np.float64))
    is_hermitian = property(lambda self: True)
    max_conn_size = property(lambda self: 1)
    adjoint = property(lambda self: self)

    def _get_conn_padded_kernel(self, state):
        return state.at[self.site].multiply(-1)[None, :], jnp.ones(1)


def pauli_x(hilbert, site):
    return PauliX(hilbert, site)
