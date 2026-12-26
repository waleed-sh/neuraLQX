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


"""Independent capture peers agree on ownership, calibration and committed artifacts."""

import socket
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from neuralqx.profile import ProfileError
from neuralqx.profile import ProfileOptions
from neuralqx.profile import ProfileTimeoutError
from neuralqx.profile.distributed.common import Rank
from neuralqx.profile.distributed.common import load_peers
from neuralqx.profile.distributed.common import rank_directory
from neuralqx.profile.distributed.shared import SharedCoordinator
from neuralqx.profile.distributed.tcp import TcpCoordinator
from neuralqx.profile.distributed.tcp import _Handler
from neuralqx.profile.distributed.tcp import _Server
from neuralqx.profile.trace.io import iter_events
from neuralqx.profile.trace.io import read_json
from neuralqx.profile.trace.io import write_json
from neuralqx.profile.trace.io import write_trace


def peers(tmp_path, transport, same_host=True, timeout=5):
    address = ""
    if transport == "tcp":
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{sock.getsockname()[1]}"
    options = ProfileOptions(
        coordinator_address=address, clock_samples=2, timeout_s=timeout
    )
    cls = TcpCoordinator if transport == "tcp" else SharedCoordinator
    coordinators = []
    for index in range(2):
        rank = Rank(
            index, 2, "shared-host" if same_host else f"host-{index}", 20 + index
        )
        hello = dict(
            rank.to_dict(),
            run_id="run",
            clock_samples=2,
            origin_ns=time.perf_counter_ns(),
        )
        root = tmp_path / str(index) if transport == "tcp" else tmp_path
        rank_directory(root, index).mkdir(parents=True)
        coordinators.append(cls(root, rank, options, hello))
    return coordinators


def test_tcp_listener_starts_without_reverse_dns(monkeypatch):
    def unexpected_lookup(host):
        pytest.fail(f"Profiler startup attempted a reverse lookup for {host}")

    monkeypatch.setattr(socket, "getfqdn", unexpected_lookup)
    with _Server(("127.0.0.1", 0), _Handler) as server:
        assert (server.server_name, server.server_port) == server.socket.getsockname()


@pytest.mark.parametrize("transport", ["shared", "tcp"])
@pytest.mark.parametrize("same_host", [True, False])
def test_capture_elects_one_sampler_per_host_and_commits_both_rank_clocks(
    tmp_path, transport, same_host
):
    root, worker = peers(tmp_path, transport, same_host=same_host)
    try:
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda peer: peer.prepare(), (worker, root)))
            assert root.telemetry_leader()
            assert worker.telemetry_leader() == (not same_host)
            for peer in (root, worker):
                directory = rank_directory(peer.root, peer.rank.index)
                write_trace(
                    directory / "trace.json.gz",
                    [{"name": peer.rank.hostname, "pid": peer.rank.pid}],
                    {},
                )
            if transport == "tcp":
                with pytest.raises(ProfileError, match="twice"):
                    worker._request("/register", worker.hello)
                with pytest.raises(ProfileError, match="finish"):
                    worker._request("/manifest/1", worker.hello)
            saved, remote = pool.map(
                lambda peer: peer.collect(dict(peer.hello)), (root, worker)
            )
        assert remote is None
        assert [read_json(p)["index"] for p in saved] == [0, 1]
        for path, peer in zip(saved, (root, worker), strict=True):
            clock = read_json(path)["clock"]
            assert clock["method"] == f"{transport}_round_trip"
            assert clock["end"]["local_ns"] >= clock["start"]["local_ns"]
            assert all(
                clock[bound]["uncertainty_ns"] >= 0 for bound in ("start", "end")
            )
            assert list(iter_events(path.with_name("trace.json.gz"))) == [
                {"name": peer.rank.hostname, "pid": peer.rank.pid}
            ]
    finally:
        worker.close()
        root.close()


@pytest.mark.parametrize("transport", ["shared", "tcp"])
@pytest.mark.parametrize("rank", [0, 1])
def test_missing_peer_expires_and_releases_transport(tmp_path, transport, rank):
    coordinators = peers(tmp_path, transport, timeout=0.15)
    c = coordinators[rank]
    try:
        with pytest.raises(ProfileTimeoutError):
            c.prepare()
    finally:
        c.close()


def test_shared_capture_rejects_mismatched_clocks_and_duplicate_registrations(tmp_path):
    a, b = peers(tmp_path, "shared")
    b.hello["clock_samples"] = 4
    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(c.prepare) for c in (a, b)]
        for future in futures:
            with pytest.raises(ProfileError, match="clock_samples"):
                future.result()
    write_json(rank_directory(tmp_path, 1) / "hello.json", a.hello)
    with pytest.raises(ProfileError, match="duplicated"):
        load_peers(tmp_path, 2, "run")


@pytest.mark.parametrize(
    "address", ["localhost", "host:99999", "host:0", "host:20/path", "[not-an-ip"]
)
def test_malformed_coordinator_is_rejected_before_collection(tmp_path, address):
    rank = Rank.detect(0, 2)
    with pytest.raises(ValueError, match="address"):
        TcpCoordinator(tmp_path, rank, ProfileOptions(coordinator_address=address), {})


@pytest.mark.parametrize(
    ("rank", "count"), [(0, None), (None, 2), (True, 2), (-1, 1), (2, 2), (0, 0)]
)
def test_rank_overrides_describe_a_real_process(rank, count):
    with pytest.raises(ValueError):
        Rank.detect(rank, count)


def test_transfer_budget_is_checked_before_announcing_remote_completion(tmp_path):
    root, worker = peers(tmp_path, "tcp")
    worker.options = replace(worker.options, max_trace_bytes=8)
    path = rank_directory(worker.root, 1) / "trace.json.gz"
    write_trace(path, [{"name": "work"}], {})
    with pytest.raises(ProfileError, match="max_trace_bytes"):
        worker._upload(path)
    assert not list(root.root.rglob("manifest.json"))
