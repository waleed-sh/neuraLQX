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


"""Start real multi-controller JAX and verify rank ownership from each exported trace."""

from tests.sharding.cluster import run_worker


def check():
    import json
    import os
    import socket
    from pathlib import Path

    import numpy as np
    from jax.experimental import multihost_utils as mh

    import jax
    from neuralqx import profile as p
    from tests.profile.test_recording import read_trace
    from tests.sharding.layouts import process_boundary_mesh
    from tests.sharding.nn.expectations import MODE_IDS
    from tests.sharding.nn.expectations import MODES
    from tests.sharding.nn.expectations import mode_context
    from tests.sharding.profile.runtime import capture

    rank = jax.process_index()
    base = Path(os.environ["NEURALQX_TEST_CLUSTER_DIR"])
    if jax.local_device_count() == 2:
        for mode, name in zip(MODES, MODE_IDS, strict=True):
            with mode_context(mode) as width:
                options = p.ProfileOptions(
                    run_id=name.replace("+", "-"), transport="shared", detail="detailed"
                )
                result = capture(base, mode, width, options)
            if rank == 0:
                trace = read_trace(result.trace_path)
                assert (
                    trace["neuralqx"]["complete"] and not trace["neuralqx"]["data_loss"]
                )
                events = [
                    r
                    for r in trace["traceEvents"]
                    if r["name"] == "weighted expectation"
                ]
                assert sorted(r["args"]["rank"] for r in events) == [0, 1]
                assert len({r["pid"] for r in events}) == 2
        return

    transport = os.environ["NEURALQX_TEST_PROFILE_TRANSPORT"]
    address = None
    if transport == "tcp":
        port = 0
        if rank == 0:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
        port = int(mh.broadcast_one_to_all(np.asarray(port, dtype=np.int32)))
        address = f"127.0.0.1:{port}"

    with process_boundary_mesh():
        root = base if transport == "shared" else base / f"host-{rank}"
        opts = p.ProfileOptions(
            run_id=transport,
            transport=transport,
            level="trace" if transport == "tcp" else "basic",
            coordinator_address=address,
            clock_samples=3,
            timeout_s=35,
            detail="detailed",
        )
        result = capture(root, (True, True, True), 2, opts)
        manifest = json.loads(result.manifest_path.read_text())
        method = {
            "tcp": "tcp_round_trip",
            "shared": "shared_round_trip",
            "offline": "unmapped",
        }[transport]
        assert manifest["index"] == rank and manifest["clock"]["method"] == method
        assert manifest["count"] == 2 and manifest["status"] == "ok"
        mh.sync_global_devices(f"commit-{transport}")
        if rank or transport == "offline":
            assert result.trace_path is None
        if rank == 0:
            if transport == "offline":
                manifests = [
                    base / f"host-{r}" / transport / f"rank-{r:05}" / "manifest.json"
                    for r in range(2)
                ]
                path = p.merge_traces(
                    manifests,
                    base / "offline.json.gz",
                    clock_offsets_ns={0: 0, 1: 0},
                )
            else:
                path = result.trace_path
            trace = read_trace(path)
            assert trace["neuralqx"]["complete"] and not trace["neuralqx"]["data_loss"]
            rows = [
                r for r in trace["traceEvents"] if r["name"] == "weighted expectation"
            ]
            assert {r["args"]["rank"] for r in rows} == {0, 1} and len(
                {r["pid"] for r in rows}
            ) == 2
            if transport == "tcp":
                native = {
                    r["name"]: r["pid"]
                    for r in trace["traceEvents"]
                    if r["ph"] == "X"
                    and r["name"].startswith("native expectation rank ")
                }
                assert set(native) == {
                    "native expectation rank 0",
                    "native expectation rank 1",
                }
                assert len(set(native.values())) == 2
        mh.sync_global_devices(f"read-{transport}")


if __name__ == "__main__":
    import faulthandler

    # Dump the stacks of both ranks before the parent kills an unresponsive
    # cluster. The normal worker exit status and the parent's timeout still apply.
    faulthandler.dump_traceback_later(120)
    try:
        run_worker(check)
    finally:
        faulthandler.cancel_dump_traceback_later()
