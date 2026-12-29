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


"""Exercise physical estimators against the dense reference on each rank."""

from tests.sharding.cluster import run_worker


def check_rank_operator_storage():
    import numpy as np
    import pytest

    import jax
    from jax.sharding import Mesh
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P
    from neuralqx.vqs.estimators.sharded import prepare_sharded_connections
    from tests.driver.reference import check_owned
    from tests.operators.reference import MatrixRows
    from tests.operators.reference import levels

    n = jax.device_count()
    mesh = Mesh(np.array(jax.devices()), ("owners",))
    sample_layout = NamedSharding(mesh, P("owners"))
    labels = np.arange(n * 4, dtype=np.int32) % n
    samples = jax.device_put(labels[:, None], sample_layout)
    matrix = np.arange(n * n, dtype=np.float32).reshape(n, n)

    def prepare(op, batch):
        x, m = op.get_conn_padded(batch)
        return x, m, None

    h = levels(n)
    op = MatrixRows(h, jax.device_put(matrix, NamedSharding(mesh, P())))
    targets, weights, owners = prepare_sharded_connections(op, samples, prepare)
    check_owned(weights, matrix[labels].reshape(-1))
    check_owned(owners, np.repeat(np.arange(len(labels)), n))
    assert targets.shape == (len(labels) * n, 1)
    distributed_rows = op.replace(matrix=jax.device_put(matrix, sample_layout))
    with pytest.raises(ValueError, match="replicated operator"):
        prepare_sharded_connections(distributed_rows, samples, prepare)


def check(workload=None):
    import jax
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh
    from tests.sharding.nn.expectations import global_values
    from tests.sharding.vqs.checks import check_layout
    from tests.sharding.vqs.checks import check_tempered
    from tests.sharding.vqs.residual import check_leakage
    from tests.sharding.vqs.test_connection_tiles import check_connection_tiles
    from tests.sharding.vqs.test_quantum_fluctuation import check_fluctuations
    from tests.vqs.adaptation import check_adaptation
    from tests.vqs.projected import check_projected_penalties
    from tests.vqs.test_exact_derivatives import check_compact_squares

    if jax.local_device_count() == 1:
        check_rank_operator_storage()
        check_connection_tiles()
        for samples, operators, width in (
            (True, False, 1),
            (False, True, 1),
            (False, False, 2),
        ):
            with execution(samples=samples, operators=operators, tensor=width):
                check_layout(
                    width,
                    True,
                    ("hermitian-sequence", "adjoint-sequence", "inverse-square"),
                    stream=operators,
                )
    elif jax.local_device_count() == 2:
        for samples, operators, width in (
            (False, False, 1),
            (True, True, 1),
            (True, False, 2),
            (False, True, 2),
        ):
            with execution(samples=samples, operators=operators, tensor=width):
                check_layout(
                    width,
                    True,
                    ("hermitian-sequence", "coherent-square", "nested"),
                    stream=operators,
                )
    elif workload == "adaptation":
        if jax.local_device_count() == 3:
            # One tensor group straddles the ranks. Local compact maxima
            # on either side of the process boundary need not be equal.
            with execution(tensor=2):
                check_compact_squares(2, False)
        with process_boundary_mesh():
            check_tempered(2)
            check_adaptation(
                True, chains=2 * jax.device_count(), width=2, read=global_values
            )
    elif workload in ("born", "importance"):
        weighted = workload == "importance"
        with process_boundary_mesh():
            check_layout(
                2,
                weighted,
                (
                    "hermitian-sequence",
                    "separate-squares",
                    "coherent-square",
                    "nested",
                    "penalty-sequence",
                ),
                stream=True,
            )
            check_fluctuations(weighted, 2)
            check_leakage(2, importance=weighted, reciprocal=weighted)
            check_projected_penalties(
                importance=weighted, chains=jax.device_count(), width=2
            )
    else:
        raise ValueError(f"Unknown distributed VQS workload {workload!r}")


if __name__ == "__main__":
    run_worker(check)
