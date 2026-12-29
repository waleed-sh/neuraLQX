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


"""A trace must describe the same expectation and gradient as the physical workload."""

import numpy as np

import jax
from neuralqx import profile as p
from tests.profile.test_recording import read_trace
from tests.sharding.nn.expectations import global_values
from tests.vqs.reference import check_estimate
from tests.vqs.reference import state_and_batch


def _expectations(case, mode):
    check_estimate(case, "coherent-square", importance=True, operator_streaming=mode[1])
    return case[0].expect_and_grad(case[1][2])


def capture(root, mode, width, options):
    case = state_and_batch(importance=True, chains=jax.device_count(), width=width)
    if jax.process_count() > 1 and options.level in ("trace", "full"):
        # Compile and drain the distributed workload before native tracing. A
        # standalone TCP capture cannot rely on another transport warming JAX.
        jax.block_until_ready(_expectations(case, mode))
    with p.Profiler(root, options=options) as session:
        rank = jax.process_index()
        with (
            p.span("weighted expectation", attributes={"rank": rank}),
            jax.profiler.TraceAnnotation(f"native expectation rank {rank}"),
        ):
            mean, grad = _expectations(case, mode)
            p.counter("global sample count", {"count": int(mean.n_samples)})
        session.step(wait_for=grad)
    records = read_trace(session.result.rank_trace)["traceEvents"]
    assert [
        r["args"]["rank"] for r in records if r["name"] == "weighted expectation"
    ] == [jax.process_index()]
    assert [
        r["args"]["count"] for r in records if r["name"] == "global sample count"
    ] == [case[3].size]
    assert any(r["name"] == "wait_for_completion" for r in records)
    if options.level in ("trace", "full"):
        import json

        rank_dir = session.result.manifest_path.parent
        (window,) = json.loads(session.result.manifest_path.read_text())["windows"]
        assert (
            window["native_events"] > 0
            and (rank_dir / window["native_trace"]).is_file()
        )
        assert list(rank_dir.rglob("*.xplane.pb"))
        assert {(d["process_index"], d["id"]) for d in window["devices"]} == {
            (rank, d.id) for d in jax.local_devices()
        }
        assert any(
            r["name"] == f"native expectation rank {rank}" and r["ph"] == "X"
            for r in records
        )
    assert np.isfinite(global_values(grad["table"])).all()
    return session.result
