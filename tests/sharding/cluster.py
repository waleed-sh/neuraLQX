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


"""Run a test worker on a small, isolated, local JAX CPU cluster."""

import faulthandler
import os
import runpy
import socket
import subprocess
import sys
import time
import traceback
from pathlib import Path


def initialize_cpu_rank(address, rank, count):
    """Initialise a local worker before any test code discovers JAX devices."""
    import jax

    jax.distributed.initialize(
        coordinator_address=address,
        coordinator_bind_address=address,
        process_id=rank,
        num_processes=count,
        local_device_ids=list(range(int(os.environ["JAX_NUM_CPU_DEVICES"]))),
        initialization_timeout=40,
        heartbeat_timeout_seconds=25,
    )
    configure_cpu_collectives()


def configure_cpu_collectives():
    """Use loopback for Gloo when the local hostname has no network address."""
    try:
        socket.getaddrinfo(
            socket.gethostname(), None, socket.AF_INET, socket.SOCK_STREAM
        )
    except socket.gaierror:
        # Gloo normally resolves the machine name separately from the JAX
        # coordinator. Offline hosts can still run a real collective on loopback.
        from jax._src import distributed
        from jax._src import xla_bridge
        from jax.extend import backend
        from jaxlib import _jax

        def loopback_client():
            transport = _jax.make_gloo_tcp_collectives(
                distributed.global_state.client,
                hostname="127.0.0.1",
            )
            return xla_bridge.make_cpu_client(collectives=transport)

        backend.register_backend_factory("cpu", loopback_client)


def run_cpu_cluster(
    module, tmp_path, *, processes=2, local_devices=1, timeout=100, worker_args=()
):
    """Run all ranks concurrently and retain each rank's output on failure."""
    from coverage import Coverage

    # Each rank is a fresh interpreter. Record the instructions run by the
    # owners of the global arrays when the parent is collecting coverage.
    launcher = [sys.executable, "-B", "-u", "-X", "faulthandler"]
    if Coverage.current() is not None:
        launcher.extend(["-m", "coverage", "run", "--parallel-mode"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        coordinator = f"127.0.0.1:{sock.getsockname()[1]}"

    # Keep CI logs separate from worker checkpoints, profiles and test data.
    log_root = os.environ.get("NEURALQX_TEST_RANK_LOG_DIR")
    log_dir = Path(log_root) / tmp_path.name if log_root else tmp_path
    log_dir.mkdir(parents=True, exist_ok=True)
    workers = []
    logs = []
    deadline = time.monotonic() + timeout
    # Use the parent's clock so slow imports count against the same deadline.
    dump_at = deadline - min(15.0, timeout / 4)
    try:
        for rank in range(processes):
            env = dict(
                os.environ,
                JAX_PLATFORMS="cpu",
                JAX_NUM_CPU_DEVICES=str(local_devices),
                PYTHONHASHSEED=str(17 + rank),
                OMP_NUM_THREADS="1",
                NEURALQX_TEST_CLUSTER_DIR=str(tmp_path),
            )
            path = log_dir / f"rank-{rank}.log"
            logs.append(path)
            with path.open("w") as stream:
                workers.append(
                    subprocess.Popen(
                        [
                            *launcher,
                            "-m",
                            "tests.sharding.cluster",
                            module,
                            str(dump_at),
                            coordinator,
                            str(rank),
                            str(processes),
                            *worker_args,
                        ],
                        cwd=Path(__file__).resolve().parents[2],
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                )
        while True:
            statuses = [worker.poll() for worker in workers]
            if all(code == 0 for code in statuses):
                return
            if any(code not in (0, None) for code in statuses):
                reason = "rank failure"
                break
            if time.monotonic() >= deadline:
                reason = f"timeout after {timeout}s"
                break
            time.sleep(0.1)
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait()
    diagnostics = "\n".join(f"{p.name}\n{p.read_text(errors='replace')}" for p in logs)
    raise AssertionError(
        f"{module}: {reason} ({processes} ranks, {local_devices} devices per rank), "
        f"statuses before cleanup {statuses}\n{diagnostics}"
    )


def run_worker(check):
    """Discover the backend only after initialization and always shut down the rank."""
    import jax

    address, rank, count, *worker_args = sys.argv[1:]
    initialize_cpu_rank(address, int(rank), int(count))
    try:
        assert jax.process_count() == int(count) and jax.process_index() == int(rank)
        assert jax.local_device_count() == int(os.environ["JAX_NUM_CPU_DEVICES"])
        assert jax.device_count() == jax.process_count() * jax.local_device_count()
        check(*worker_args)
    except BaseException:
        # A peer can still be in a collective when this rank starts shutdown.
        # Record the original error before shutdown has a chance to block.
        traceback.print_exc()
        raise
    finally:
        jax.distributed.shutdown()


def _run_rank():
    """Arm the stack dump before importing JAX or the worker module."""
    module, dump_at = sys.argv[1:3]
    del sys.argv[1:3]
    case = os.environ.get("PYTEST_CURRENT_TEST", module)
    print(f"{case} | rank {sys.argv[2]} | {module}")
    faulthandler.dump_traceback_later(max(0.01, float(dump_at) - time.monotonic()))
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    finally:
        faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    _run_rank()
