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

import os
import socket
import subprocess
import sys
import time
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


def run_cpu_cluster(module, tmp_path, *, processes=2, local_devices=1, timeout=100):
    """Run all ranks concurrently and retain each rank's output on failure."""
    from coverage import Coverage

    # Each rank is a fresh interpreter. Record the instructions run by the
    # owners of the global arrays when the parent is collecting coverage.
    # Keep a Python stack in the rank log if a native backend crashes.
    launcher = [sys.executable, "-B", "-X", "faulthandler"]
    if Coverage.current() is not None:
        launcher.extend(["-m", "coverage", "run", "--parallel-mode"])
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        coordinator = f"127.0.0.1:{sock.getsockname()[1]}"

    workers = []
    logs = []
    deadline = time.monotonic() + timeout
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
            path = tmp_path / f"rank-{rank}.log"
            logs.append(path)
            with path.open("w") as stream:
                workers.append(
                    subprocess.Popen(
                        [
                            *launcher,
                            "-m",
                            module,
                            coordinator,
                            str(rank),
                            str(processes),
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
            if (
                any(code not in (0, None) for code in statuses)
                or time.monotonic() >= deadline
            ):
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
        f"Ranks exited or timed out with statuses {statuses}\n{diagnostics}"
    )


def run_worker(check):
    """Discover the backend only after initialization and always shut down the rank."""
    import jax

    address, rank, count = sys.argv[1:]
    initialize_cpu_rank(address, int(rank), int(count))
    try:
        assert jax.process_count() == int(count) and jax.process_index() == int(rank)
        assert jax.local_device_count() == int(os.environ["JAX_NUM_CPU_DEVICES"])
        assert jax.device_count() == jax.process_count() * jax.local_device_count()
        check()
    finally:
        jax.distributed.shutdown()
