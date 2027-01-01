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


"""Check expectations, complex gradients and ragged compact rows across real processes."""

from tests.sharding.cluster import run_worker


def check_wilson_characters():
    import numpy as np

    import jax
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from neuralqx.hilbert import SU2Hilbert
    from neuralqx.operator.prebuilt.su2 import HolonomyOperator
    from tests.operators.prebuilt.su2.reference import triangle_graph
    from tests.sharding.layouts import work_mesh

    graph = triangle_graph()
    hilbert = SU2Hilbert(graph, two_j_max=3, exact=True)
    op = HolonomyOperator(hilbert, graph.dressed_minimal_loops()[0])
    ids = np.tile(np.roll(np.arange(4), jax.process_index()), jax.local_device_count())
    local = np.repeat(ids[:, None], 3, axis=1).astype(np.int32)
    x = jax.make_array_from_process_local_data(
        NamedSharding(work_mesh(), P("chains", None)), local
    )
    targets, weights = op.get_conn_padded(x)
    assert not targets.is_fully_addressable and not weights.is_fully_addressable
    for source, ts, ws in zip(
        x.addressable_shards,
        targets.addressable_shards,
        weights.addressable_shards,
        strict=True,
    ):
        assert source.device == ts.device == ws.device
        for row, labels, coeff in zip(
            np.asarray(source.data),
            np.asarray(ts.data),
            np.asarray(ws.data),
            strict=True,
        ):
            active = coeff != 0
            np.testing.assert_array_equal(
                labels[active], np.repeat(labels[active, :1], 3, axis=1)
            )
            result = np.zeros(4, dtype=complex)
            np.add.at(result, labels[active, 0], coeff[active])
            np.testing.assert_allclose(
                result, abs(np.arange(4) - row[0]) == 1, atol=1e-6
            )


def check():
    import numpy as np
    from jax.experimental import multihost_utils

    import jax
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh

    from .compact import check_compact
    from .compact import check_table_packing
    from .expectations import distributed_expectation

    if jax.local_device_count() > 2:
        from .test_diagonal_aggregation import check_diagonal_rows

        with process_boundary_mesh() as mesh:
            check_diagonal_rows(mesh)
            check_diagonal_rows(mesh, deduplicate=True)
            samples, _ = distributed_expectation("coherent-square", True)
            assert not samples.is_fully_addressable
            distributed_expectation("independent-squares", False)
        return

    with execution(operators=True):
        check_wilson_characters()
        check_table_packing()
        for kind in ("linear", "coherent-square", "independent-squares", "destructive"):
            samples, value = distributed_expectation(kind, False)
            assert not samples.is_fully_addressable
            means = np.asarray(multihost_utils.process_allgather(np.asarray(value)))
            np.testing.assert_allclose(means, means[0], rtol=0, atol=2e-6)
        check_compact(False)

    if jax.local_device_count() == 2:
        with execution(operators=True, tensor=2):
            samples, _ = distributed_expectation("independent-squares", True)
            assert not samples.is_fully_addressable
            check_compact(False)


if __name__ == "__main__":
    run_worker(check)
