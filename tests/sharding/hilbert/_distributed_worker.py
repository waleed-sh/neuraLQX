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

from ..cluster import initialize_cpu_rank


def main(address, rank, count):
    initialize_cpu_rank(address, rank, count)
    try:
        from jax.experimental import multihost_utils

        from neuralqx.graph import Graph
        from neuralqx.hilbert import SU2GaugeInvariantHilbert
        from tests.hilbert.reference import product_states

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

        from itertools import product

        from jax.sharding import Mesh
        from jax.sharding import NamedSharding
        from jax.sharding import PartitionSpec as P
        from neuralqx.hilbert import HeterogeneousHilbert
        from neuralqx.hilbert import HeterogeneousLocalSpace
        from neuralqx.hilbert import SU2PeterWeylHilbert
        from neuralqx.hilbert import U1GaugeInvariantHilbert
        from tests.sharding.layouts import check_slices

        mesh = Mesh(np.array(jax.devices()), ("chains",))
        layout = NamedSharding(mesh, P("chains"))
        # Supply only this rank's slice. The leading index is global and the last
        # state of rank 0 sits immediately before the first state of rank 1.
        ids = jax.make_array_from_process_local_data(
            layout, np.arange(6 * rank, 6 * (rank + 1), dtype=np.int32)
        )
        assert not ids.is_fully_addressable
        path = Graph([(a, b), (b, (2, 0, 0))], is_planar=True)
        domains = ((3, -1, 5), (2, -2, 8, 7))
        mixed = HeterogeneousHilbert(
            path, HeterogeneousLocalSpace(edge_spaces=dict(enumerate(domains)))
        )
        table = np.asarray(list(product(*domains)))
        configurations = jax.jit(
            mixed.numbers_to_states,
            out_shardings=NamedSharding(mesh, P("chains", None)),
        )(ids)
        check_slices(configurations, table, partitions=jax.device_count())
        ranks = jax.jit(mixed.states_to_numbers, out_shardings=layout)(configurations)
        check_slices(ranks, np.arange(12), partitions=jax.device_count())
        checked_rank = jax.jit(
            lambda x: mixed.states_to_numbers(x, validate=True), out_shardings=layout
        )
        with jax.transfer_guard("disallow"):
            checked = checked_rank(configurations).block_until_ready()
        check_slices(checked, np.arange(12), partitions=jax.device_count())

        # Reconstruct a dependent charge using only this rank's labels.
        gauge = U1GaugeInvariantHilbert(path, cutoff=6, gauge_fixing=[[[0], ["-1"]]])
        decode = jax.jit(
            lambda x: gauge.numbers_to_states(x, validate=False),
            out_shardings=NamedSharding(mesh, P("chains", None)),
        )
        encode = jax.jit(gauge.states_to_numbers, out_shardings=layout)
        with jax.transfer_guard("disallow"):
            rows = decode(ids).block_until_ready()
            labels = encode(rows).block_until_ready()
        charges = np.arange(12) - 6
        check_slices(
            rows, np.column_stack((-charges, charges)), partitions=jax.device_count()
        )
        check_slices(labels, np.arange(12), partitions=jax.device_count())

        pw = SU2PeterWeylHilbert(path, two_j_max=2)
        triples = np.array(
            [
                (j, m, n)
                for j in range(3)
                for m in range(-j, j + 1, 2)
                for n in range(-j, j + 1, 2)
            ]
        )
        for k, component in enumerate(jax.jit(pw.decode)(ids)):
            check_slices(component, triples[:12, k], partitions=jax.device_count())
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))
