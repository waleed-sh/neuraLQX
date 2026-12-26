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

from ..cluster import initialize_cpu_rank


def main(address, rank, count):
    initialize_cpu_rank(address, rank, count)
    try:
        from jax.experimental import multihost_utils

        from neuralqx.graph import Graph
        from neuralqx.hilbert import U1GaugeInvariantHilbert

        assert jax.process_count() == count and jax.process_index() == rank
        assert jax.device_count() == count * jax.local_device_count()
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

        # Independent processes must assign the same numerical identifiers to
        # keyed links, dual vertices and oriented loops used by compiled operators.
        from hashlib import sha256
        from itertools import chain

        from jax.sharding import Mesh
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P

        mesh = Mesh(np.array(jax.devices()), ("links",))
        partition = NamedSharding(mesh, P("links", None))
        for arrows in (
            [(a, b), (b, a), (a, b)],
            [(a, a), (a, b), (b, c), (c, b)],
            [(a, b), (c, b), (c, a)],
        ):
            g = Graph(arrows, is_planar=True)
            fingerprint = []
            for e in g.edges:
                assert g.dual_vertex_to_edge(g.map_edge_to_dual_vertex(e)) == e
                fingerprint.extend(
                    (
                        g.edge_to_index(e),
                        *e.start,
                        *e.end,
                        e.key,
                        g.map_edge_to_dual_vertex(e),
                    )
                )
            for circuit in g.dressed_minimal_loops():
                fingerprint.extend(
                    chain.from_iterable(
                        (g.edge_to_index(e), int(action["type"] == "creation"))
                        for e, action in circuit.dressed_edges
                    )
                )
            digest = np.frombuffer(
                sha256(np.array(fingerprint, dtype="<i8").tobytes()).digest(),
                dtype=np.uint8,
            )
            digests = np.asarray(multihost_utils.process_allgather(digest))
            np.testing.assert_array_equal(
                digests, np.broadcast_to(digest, digests.shape)
            )
            space = U1GaugeInvariantHilbert(g, cutoff=1, auto_constraint=True)
            incidence = np.array(
                [
                    [int(src == v) - int(dst == v) for src, dst in arrows]
                    for v in dict.fromkeys(v for pair in arrows for v in pair)
                ]
            )
            local = np.random.default_rng(413 + rank).integers(
                -1, 2, (12, len(arrows)), dtype=np.int32
            )
            local[::3] = 0
            x = jax.make_array_from_process_local_data(partition, local)
            assert not x.is_fully_addressable
            mask = jax.jit(
                space.is_valid, out_shardings=NamedSharding(mesh, P("links"))
            )(x)
            expected = np.all((local @ incidence.T) % 3 == 0, axis=1)
            for shard in mask.addressable_shards:
                start = (shard.index[0].start or 0) - rank * len(local)
                np.testing.assert_array_equal(
                    shard.data, expected[start : start + len(shard.data)]
                )
            assert int(mask.sum()) == np.sum(
                multihost_utils.process_allgather(np.int32(expected.sum()))
            )
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
