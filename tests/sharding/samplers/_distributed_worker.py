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


"""Global arrays, distinct process streams, exact local logs and stateful replay."""

from tests.sharding.cluster import run_worker


def check_binary_kernel():
    from neuralqx.hilbert import ExplicitLocalSpace
    from neuralqx.hilbert import HeterogeneousDiscreteHilbert
    from neuralqx.hilbert import HeterogeneousLocalSpace
    from neuralqx.sampler import MetropolisLocal
    from tests.samplers.reference import path_graph
    from tests.samplers.reference import single_site_proposal

    from .reference import independent_step

    pairs = ((3, -1), (-2, 0))
    basis, q = single_site_proposal(pairs, "local")
    domains = {i: ExplicitLocalSpace(pair) for i, pair in enumerate(pairs)}
    space = HeterogeneousDiscreteHilbert(
        path_graph(2), HeterogeneousLocalSpace(edge_spaces=domains)
    )
    sampler = MetropolisLocal(space, n_chains_per_device=len(basis) * 512, sweep_size=1)
    independent_step(sampler, basis, [(1.0, q)], 43, 512)


def check_gauge_kernels():
    import numpy as np

    from neuralqx.graph import Graph
    from neuralqx.hilbert import SU2Hilbert
    from neuralqx.hilbert import U1GaugeInvariantHilbert
    from neuralqx.sampler import MetropolisSampler
    from neuralqx.sampler import MetropolisSU2
    from neuralqx.sampler import MetropolisU1Gauge
    from neuralqx.sampler import SU2ExchangeRule
    from tests.samplers.rules.su2_reference import component_matrix
    from tests.samplers.rules.su2_reference import dipole_states

    from .reference import independent_step

    a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
    graph = Graph([(a, b), (c, b), (c, a)])
    u1 = U1GaugeInvariantHilbert(graph, cutoff=1, auto_constraint=True)
    flux = np.arange(-1, 2)[:, None] * np.array([[1, -1, 1]])
    replicates = 512
    u1_rule = MetropolisU1Gauge(
        u1,
        n_chains_per_device=len(flux) * replicates,
        adjacency=True,
        sweep_size=1,
        reset_chains=True,
    )
    independent_step(
        u1_rule, flux, [(1.0, (np.ones((3, 3)) - np.eye(3)) / 2)], 81, replicates
    )

    spins = dipole_states(4, 1, None)
    su2 = SU2Hilbert(Graph([(a, b, k) for k in range(4)]), two_j_max=1)
    opts = dict(
        n_chains_per_device=len(spins) * replicates, reset_chains=True, sweep_size=1
    )
    embedded = MetropolisSU2(
        su2,
        weights=[0.2] * 5,
        coherent_loop_probability=0.4,
        stay_probability=0.125,
        **opts,
    )
    families = ("loop", "edge", "vertex", "global", "exchange")
    kernels = [
        (0.875 * 0.2, component_matrix(spins, 4, 1, None, family, coherence=0.4))
        for family in families
    ]
    independent_step(
        embedded, spins, [*kernels, (0.125, np.eye(len(spins)))], 57, replicates
    )
    exchange = MetropolisSampler(su2, rule=SU2ExchangeRule(), **opts)
    independent_step(exchange, spins, [(1.0, kernels[-1][1])], 29, replicates)


def check():
    import os
    from pathlib import Path

    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import multihost_utils

    import jax
    from neuralqx.sampler import MetropolisExchange
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.sampler import MetropolisNeighbor
    from tests.samplers.reference import levels
    from tests.samplers.reference import log_model
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh

    from .checkpoint import round_trip
    from .history import check_history
    from .importance import check_blur

    if jax.local_device_count() > 2:
        with process_boundary_mesh():
            check_binary_kernel()
            check_gauge_kernels()
            check_history(True, compiled_start=True)
        return

    with execution():
        check_binary_kernel()
        check_gauge_kernels()
        for factory, options in (
            (MetropolisLocal, {}),
            (MetropolisNeighbor, {}),
            (MetropolisExchange, dict(clusters=[(0, 1)], probabilities=[3.0])),
        ):
            sampler = factory(
                levels(3, 2), n_chains_per_device=9, sweep_size=1, **options
            )
            p = jnp.array([0.19, -0.23])
            init = sampler.reset(log_model, p, key=67)
            (x, lp), end = sampler.sample(
                log_model, p, state=init, chain_length=5, return_log_probabilities=True
            )
            a, half = sampler.sample(log_model, p, state=init, chain_length=2)
            b, resumed = sampler.sample(log_model, p, state=half, chain_length=3)
            assert x.shape == (9 * jax.device_count(), 5, 2)
            assert (
                not x.is_fully_addressable
                and len(x.addressable_shards) == jax.local_device_count()
            )
            for xs, ls, first, last in zip(
                x.addressable_shards,
                lp.addressable_shards,
                a.addressable_shards,
                b.addressable_shards,
                strict=True,
            ):
                local = np.asarray(xs.data)
                np.testing.assert_array_equal(
                    local, np.concatenate((first.data, last.data), axis=1)
                )
                np.testing.assert_allclose(
                    ls.data, 2 * (local @ np.asarray(p)), atol=1e-6
                )
                if factory is MetropolisExchange:
                    np.testing.assert_array_equal(
                        np.sort(local, axis=-1),
                        np.broadcast_to(np.sort(local[:, :1], axis=-1), local.shape),
                    )
            local_keys = np.concatenate(
                [
                    np.asarray(s.data)
                    for s in jax.random.key_data(end.rng).addressable_shards
                ]
            )
            keys = np.asarray(multihost_utils.process_allgather(local_keys, tiled=True))
            assert len(np.unique(keys, axis=0)) == jax.device_count()
            assert int(resumed.n_steps) == 9 * jax.device_count() * 5
            accepted = sum(
                int(np.sum(s.data)) for s in end.n_accepted_per_chain.addressable_shards
            )
            total = np.sum(multihost_utils.process_allgather(np.int32(accepted)))
            assert int(end.n_accepted) == total
        check_blur("compact", 1)
        check_history(False)
        round_trip(Path(os.environ["NEURALQX_TEST_CLUSTER_DIR"]) / "chains.nqx", True)

    if jax.local_device_count() == 2:
        with execution(tensor=2):
            check_gauge_kernels()
            check_history(True, compiled_start=True)
            sampler = MetropolisNeighbor(levels(3), n_chains_per_device=5)
            n = jax.device_count() // 2
            rows, end = sampler.sample(
                log_model, jnp.array([0.3]), key=28, chain_length=3
            )
            assert rows.shape == (5 * n, 3, 1) and not rows.is_fully_addressable
            assert end.rng.shape == (n,) and int(end.n_steps) == 5 * n * 3
            for shard in rows.addressable_shards:
                np.testing.assert_array_less(np.asarray(shard.data), 3)


if __name__ == "__main__":
    run_worker(check)
