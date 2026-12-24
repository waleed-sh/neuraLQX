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


"""Check sharded linear and squared local actions, padding, and their transposes."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P
from neuralqx.jax.sharding.arrays import place_global_array
from neuralqx.jax.sharding.operators.dispatch import sharded_operator_term_values
from neuralqx.jax.sharding.operators.planning import plan_operator_dispatch
from neuralqx.jax.sharding.operators.squared import sharded_squared_values
from neuralqx.jax.sharding.operators.squared import squared_term_plan
from neuralqx.jax.tensor_parallel import tensor_mesh
from tests.driver.reference import LOGS
from tests.driver.reference import check_owned
from tests.driver.reference import physical_gradient
from tests.driver.reference import table_log
from tests.operators.reference import A
from tests.operators.reference import B
from tests.operators.reference import MatrixRows
from tests.operators.reference import matrices
from tests.sharding.layouts import execution

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


class DiagonalRows(MatrixRows):
    @property
    def max_conn_size(self):
        return 1

    @property
    def is_diagonal(self):
        return True

    def _get_conn_padded_kernel(self, state):
        return state[None], self.matrix[state[0], state[0]][None]


@pytest.mark.parametrize("samples", [False, True])
def test_eager_dispatch_reuses_trace_with_new_model_samples_matrices_and_weights(
    samples,
):
    n = jax.device_count()
    a, b, _ = matrices()
    labels = np.tile([0, 1, 2, 0, 2], n)
    options = dict(
        enabled=True,
        chunk_size=7,
        operator_streaming=True,
        operator_streaming_chunk_size=3,
    )

    def inputs(first, second, weight, logs, states):
        terms = (
            SimpleNamespace(operator=first, coefficient=jnp.array(weight)),
            SimpleNamespace(operator=second, coefficient=jnp.array(0.5j)),
        )
        return (
            table_log,
            {"table": jnp.asarray(logs[:, None])},
            terms,
            jnp.asarray(states[:, None]),
        )

    with execution(samples=samples, operators=True):
        initial = inputs(a, b, 0.4, LOGS[0], labels)
        changed = inputs(b, a, -0.75, LOGS[1], labels[::-1])
        first = sharded_operator_term_values(*initial, **options)
        # An outer jit would conceal repeated tracing in the eager VMC loop.
        with jax.no_tracing(), jax.transfer_guard_device_to_host("disallow_explicit"):
            second = sharded_operator_term_values(*changed, **options)
        for rows, logs, indices, matrix in (
            (first, LOGS[0], labels, 0.4 * A + 0.5j * B),
            (second, LOGS[1], labels[::-1], -0.75 * B + 0.5j * A),
        ):
            psi = np.exp(logs)
            check_owned(rows, (matrix @ psi / psi)[indices])


@pytest.mark.parametrize("operation", ["diagonal", "mixed", "squares"])
@pytest.mark.parametrize(
    "layout", ["operators", "samples-operators", "operators-tensor"]
)
@pytest.mark.parametrize("stream", [False, True])
def test_local_action_and_pullback_for_unequal_widths_and_padding(
    operation, layout, stream
):
    n = jax.device_count()
    tensor = layout == "operators-tensor"
    samples = layout == "samples-operators"
    if layout != "operators" and (n < 4 or n % 2):
        pytest.skip("requires independent work on two different mesh axes")
    width = 2 if tensor else 1
    with execution(samples=samples, operators=True, tensor=width):
        a, b, _ = matrices()
        diag = np.diag([0.3, -1.2, 0.6])
        d = DiagonalRows(a.hilbert, jnp.asarray(diag), hermitian=True)
        parents = (d,) if operation == "diagonal" else (a, b, d)
        matrices_np = (diag,) if operation == "diagonal" else (A, B, diag)
        coefficients = (0.7,) if operation == "diagonal" else (-0.3j, 0.4, 1.1)
        terms = tuple(
            SimpleNamespace(operator=p, coefficient=c)
            for p, c in zip(parents, coefficients, strict=True)
        )
        labels = np.tile([2, 0, 1, 0, 2], n)
        x = jnp.asarray(labels[:, None], dtype=jnp.int32)
        if samples:
            plan = plan_operator_dispatch(
                tuple(op.max_conn_size for op in parents),
                sample_count=len(labels),
                enabled=True,
            )
            assert plan.sample_partitions > 1
            if len(parents) > 1:
                assert plan.operator_partitions > 1
        z = LOGS[0]
        params = jnp.asarray(np.repeat(z[:, None] / width, width, axis=1))
        if tensor:
            mesh = tensor_mesh()
            params = place_global_array(
                params, NamedSharding(mesh, P(None, mesh.axis_names[-1]))
            )
        options = dict(
            chunk_size=4, operator_streaming=stream, operator_streaming_chunk_size=3
        )
        samples = np.linspace(0.25, 1.0, len(labels))
        if operation == "squares":
            plan = squared_term_plan(parents, len(x), enabled=True)
            assert plan is not None

        def local(p):
            if operation == "squares":
                return sharded_squared_values(
                    table_log, {"table": p}, x, parents, plan, **options
                )
            return sharded_operator_term_values(
                table_log,
                {"table": p},
                terms,
                x,
                enabled=True,
                profile_indices=tuple(reversed(range(len(parents)))),
                **options,
            )

        def reference(q):
            psi = np.exp(q)
            actions = np.asarray([(m @ psi / psi)[labels] for m in matrices_np])
            if operation == "squares":
                return (abs(actions) ** 2).sum(axis=0)
            return np.asarray(coefficients) @ actions

        check_owned(local(params), reference(z), atol=1e-5)
        derivative = jax.grad(lambda p: jnp.dot(jnp.asarray(samples), local(p).real))(
            params
        ).conj()
        ref = physical_gradient(lambda q: np.dot(samples, reference(q).real), z)
        check_owned(derivative, np.broadcast_to(ref[:, None], params.shape), atol=8e-5)
