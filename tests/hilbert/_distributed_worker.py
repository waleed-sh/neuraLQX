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


"""Count disjoint spin network configurations on each JAX rank."""

import sys

import numpy as np

import jax

from ..distributed import initialize_cpu_rank


def main(address, rank, count):
    initialize_cpu_rank(address, rank, count)
    try:
        from jax.experimental import multihost_utils

        from neuralqx.graph import Graph
        from neuralqx.hilbert import SU2GaugeInvariantHilbert

        from .reference import product_states

        assert count == jax.process_count() == 2 and rank == jax.process_index()
        a, b = (0, 0, 0), (1, 0, 0)
        space = SU2GaugeInvariantHilbert(Graph([(a, b)] * 4, is_planar=True), 1)
        # Each process owns configurations with a different first doubled spin.
        states = product_states([rank], *[(0, 1)] * 3, range(3), range(3))
        valid = np.asarray(jax.jit(space.is_valid)(states))
        spins = states[valid, :4].sum(1)
        counts = np.bincount(spins, minlength=5).astype(np.int32)
        gathered = np.asarray(multihost_utils.process_allgather(counts))
        # Two half spins have a unique singlet. Four have two singlets at
        # each end of the dipole, giving four independent spin networks.
        np.testing.assert_array_equal(gathered, [[1, 0, 3, 0, 0], [0, 0, 3, 0, 4]])
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
