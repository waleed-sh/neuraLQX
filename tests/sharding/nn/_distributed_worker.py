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


"""Numerical checks on non-addressable network parameters and chain batches."""

from tests.sharding.cluster import run_worker


def check():

    import jax
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh

    from .expectations import check_energy
    from .layers import check_layer
    from .sampling import check_sampler

    parts = jax.local_device_count()
    if parts == 1:
        with execution(samples=False, tensor=2):
            for name in ("sequential", "graph", "embed", "layer_norm"):
                check_layer(name)
        state = check_energy("rbm", (False, False, True), "even")
        assert any(
            not p.is_fully_addressable for p in jax.tree.leaves(state.parameters)
        )
        check_sampler("gnn", (True, False, False))
    elif parts == 2:
        from .frameworks import check_callable

        for full in (False, True):
            check_callable(full, False, True)
        for kind, projection in (
            ("rnn", "nonvacuum"),
            ("cnn", "even"),
            ("jastrow", "plain"),
        ):
            check_energy(kind, (True, True, True), projection, streaming=True)
        check_sampler("rnn", (True, False, True), True)
    else:
        with process_boundary_mesh():
            if parts == 4:
                from .estimator_actions import check_tensor_estimator

                check_sampler("jastrow", (True, True, True), True)
                for squared in (False, True):
                    check_tensor_estimator(squared, True, 1.5)
            check_layer("sequential")
            state = check_energy(
                "mlp", (True, True, True), "even", streaming=True, square=True
            )
            assert not state.samples.is_fully_addressable
            kinds = ("gnn", "cnn") if parts == 3 else ("rbm", "jastrow", "rnn")
            for kind in kinds:
                check_energy(kind, (True, True, True), "phase", streaming=True)
            check_sampler("rnn", (True, True, True), True)


if __name__ == "__main__":
    run_worker(check)
