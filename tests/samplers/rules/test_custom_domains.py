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


"""Rules on public user-defined local domains alongside arithmetic sites."""

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.hilbert import AbstractLocalSpace
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import LocalRange
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisNeighbor
from neuralqx.utils.struct import field

from ..reference import check_kernel
from ..reference import path_graph
from ..reference import single_site_proposal


class PowersOfTwo(AbstractLocalSpace):
    count: int = field(static=True)
    dtype = np.dtype(np.int32)

    def __hash__(self):
        return hash((type(self), self.count))

    @property
    def local_size(self):
        return self.count

    def all_values(self, *, dtype=None):
        return self.indices_to_values(jnp.arange(self.count), dtype=dtype)

    def indices_to_values(self, indices, *, dtype=None):
        return jnp.left_shift(1, indices).astype(self.dtype if dtype is None else dtype)

    def values_to_indices(self, values):
        return jnp.argmax(jnp.asarray(values)[..., None] == self.all_values(), axis=-1)

    def contains(self, values):
        return jnp.any(jnp.asarray(values)[..., None] == self.all_values(), axis=-1)


@pytest.mark.parametrize(
    "kind,factory", [("local", MetropolisLocal), ("neighbor", MetropolisNeighbor)]
)
def test_custom_domain_all_values_works_inside_a_compiled_sampler(kind, factory):
    domain = HeterogeneousLocalSpace(
        edge_spaces={0: PowersOfTwo(3), 1: LocalRange(-2, 2, 2)}
    )
    space = HeterogeneousDiscreteHilbert(path_graph(2), domain)
    basis, q = single_site_proposal(((1, 2, 4), (-2, 0)), kind)
    sampler = factory(space, n_chains=len(basis) * 1024)
    check_kernel(
        sampler, basis, q, replicates=1024, parameters=jnp.array([0.15, -0.21])
    )
