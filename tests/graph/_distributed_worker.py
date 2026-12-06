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


"""Check that independently constructed graph metadata survives a collective."""

import sys

import numpy as np

import jax

from ..distributed import initialize_cpu_rank


def main(address, rank, count):
    initialize_cpu_rank(address, rank, count)
    try:
        from jax.experimental import multihost_utils

        from neuralqx.graph import Graph
        from neuralqx.hilbert import U1GaugeInvariantHilbert

        assert jax.process_count() == count and jax.process_index() == rank
        assert jax.device_count() == count and jax.local_device_count() == 1
        a, b, c = (3, 0, 0), (0, 2, 0), (0, 0, 1)
        graph = Graph([(a, b), (c, b), (c, a)])
        (loop,) = graph.dressed_minimal_loops()
        shift = np.zeros(3, dtype=np.int32)
        for edge, action in loop.dressed_edges:
            shift[graph.edge_to_index(edge)] = 1 if action["type"] == "creation" else -1
        # Both traversals represent the triangle. Every process must choose the same one.
        np.testing.assert_array_equal(shift * shift[0], [1, -1, 1])
        space = U1GaugeInvariantHilbert(
            graph, cutoff=1, gauge_dimensions=1, auto_constraint=True
        )
        state = np.array([1, -1, 1] if rank == 0 else [1, 0, 1], dtype=np.int32)
        valid = int(jax.jit(space.is_valid)(state))
        local = np.array([rank, valid, *shift], dtype=np.int32)
        rows = np.asarray(multihost_utils.process_allgather(local))
        np.testing.assert_array_equal(rows[:, 0], np.arange(count))
        np.testing.assert_array_equal(rows[:, 1], np.arange(count) == 0)
        np.testing.assert_array_equal(rows[:, 2:], np.broadcast_to(shift, (count, 3)))
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
