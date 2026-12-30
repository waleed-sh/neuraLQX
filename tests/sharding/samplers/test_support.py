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


"""Support recovery, stateful rules, and communication in the chain loop."""

import re

import jax.numpy as jnp
import numpy as np
import pytest

import jax
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec
from neuralqx.hilbert import CallableDiscreteConstraint
from neuralqx.hilbert import ExplicitLocalSpace
from neuralqx.hilbert import HeterogeneousDiscreteHilbert
from neuralqx.hilbert import HeterogeneousLocalSpace
from neuralqx.hilbert import LinearConstraint
from neuralqx.jax.sharding import place_sample_batch
from neuralqx.jax.sharding import sample_mesh
from neuralqx.jax.sharding import sample_partition_spec
from neuralqx.sampler import FunctionalRule
from neuralqx.sampler import MetropolisLocal
from neuralqx.sampler import MetropolisSampler
from neuralqx.utils.errors import NeuralqxRuntimeError
from tests.samplers.reference import levels
from tests.samplers.reference import log_model
from tests.samplers.reference import path_graph
from tests.sharding.layouts import check_slices
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

from .history import check_history

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def projected(p, rows):
    return jnp.where(rows[:, 0] == 1, p[0], -jnp.inf)


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("reachable", [True, False])
def test_one_partition_starting_on_a_node_recovers_or_reports_failure(
    tensor, reachable
):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):

        def step(s, apply, params, state, key, x):
            return (1 - x if reachable else x), None

        sampler = MetropolisSampler(
            levels(2),
            n_chains_per_device=3,
            rule=FunctionalRule(step),
            sweep_size=1,
            reset_chains=True,
        )
        p = jnp.array([0.3])
        initial = sampler.init_state(projected, p, key=9)
        x = np.ones((sampler.n_chains, 1), np.int32)
        x[-3:] = 0
        sigma = place_sample_batch(jnp.asarray(x))
        initial = initial.replace(
            sigma=sigma, log_prob=sampler.log_probability(projected, p, sigma)
        )
        if not reachable:
            with pytest.raises(
                jax.errors.JaxRuntimeError,
                match="could not initialize every chain at finite wavefunction density",
            ):
                jax.block_until_ready(
                    sampler.sample(projected, p, state=initial, chain_length=1)
                )
            # A support failure belongs to this batch. The same compiled sampler
            # must still accept valid initial data and finish its pending effects.
            good = jnp.ones_like(sigma)
            recovered = initial.replace(
                sigma=good, log_prob=sampler.log_probability(projected, p, good)
            )
            valid, _ = sampler.sample(projected, p, state=recovered, chain_length=1)
            np.testing.assert_array_equal(valid, 1)
            jax.effects_barrier()
            return
        (samples, logs), end = sampler.sample(
            projected, p, state=initial, chain_length=3, return_log_probabilities=True
        )
        check_slices(
            samples,
            np.ones((sampler.n_chains, 3, 1)),
            partitions=sampler.sample_device_count,
        )
        np.testing.assert_allclose(logs, 0.6)
        assert int(end.n_steps) == 3 * sampler.n_chains
        assert int(end.n_accepted) == 0


def finite_log(p, x):
    return log_model(p, x)


finite_log.has_projector = False


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("redraw", [False, True])
def test_rejection_is_checked_across_sample_partitions(tensor, redraw):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor, mesh_sample_axis_name="walkers"):
        space = levels(2, 3)
        p = jnp.zeros(3)

        def start(constraint):
            sampler = MetropolisLocal(
                space.with_constraint(constraint),
                n_chains_per_device=3,
                reset_chains=redraw,
            )
            return sampler.reset(finite_log, p, key=12)

        state = start(LinearConstraint.sum((0, 1, 2), 1))
        layout = NamedSharding(sample_mesh(), sample_partition_spec(2))
        assert state.sigma.sharding.is_equivalent_to(layout, 2)
        np.testing.assert_array_equal(state.sigma.sum(-1), 1)

        def reject_one_partition(x):
            return jnp.broadcast_to(jax.lax.axis_index("walkers") != 1, x.shape[:-1])

        with pytest.raises(NeuralqxRuntimeError, match="rejection"):
            start(CallableDiscreteConstraint(reject_one_partition))


@pytest.mark.parametrize("sweep", [1, 3])
def test_functional_rule_metadata_and_counters_are_updated_once_per_transition(sweep):
    with execution():

        def advance(s, apply, p, state, key, x):
            return 1 - x, None, {"count": state.rule_state["count"] + 1}

        def reset(s, apply, p, state):
            return {"count": state.rule_state["count"] + 4}

        rule = FunctionalRule(
            advance, init_state_fn=lambda *args: {"count": jnp.int32(2)}, reset_fn=reset
        )
        sampler = MetropolisSampler(
            levels(2), rule=rule, n_chains_per_device=5, sweep_size=sweep
        )
        p = jnp.zeros(1)
        state = sampler.reset(finite_log, p, key=81)
        result, end = sampler.sample(finite_log, p, state=state, chain_length=4)
        offsets = (sweep * np.arange(1, 5)) % 2
        expected = (np.asarray(state.sigma)[:, None, :] + offsets[None, :, None]) % 2
        check_slices(result, expected, partitions=jax.device_count())
        assert end.rule_state["count"].sharding.is_fully_replicated
        assert int(end.rule_state["count"]) == 6 + 4 * sweep
        assert int(end.n_steps) == int(end.n_accepted) == sampler.n_chains * 4 * sweep


@pytest.mark.parametrize("tensor", [1, 2])
@pytest.mark.parametrize("reset_chains", [True, False])
@pytest.mark.parametrize("compiled_start", [False, True])
def test_custom_rule_keeps_explicit_per_chain_history_with_its_chain(
    tensor, reset_chains, compiled_start
):
    if tensor == 2:
        needs_tensor_group()
    with execution(tensor=tensor):
        check_history(reset_chains, compiled_start)


@pytest.mark.parametrize("tensor", [1, 2])
def test_chain_history_includes_support_repair_only_on_the_partition_that_needed_it(
    tensor,
):
    if tensor == 2:
        needs_tensor_group()

    def initialize(s, apply, p, k):
        return place_sample_batch(jnp.zeros((s.n_chains, 2), jnp.int32))

    def flip(s, apply, p, state, k, x):
        return 1 - x, None, state.rule_state + (x == jnp.arange(2))

    with execution(tensor=tensor):
        rule = FunctionalRule(flip, init_state_fn=initialize)
        sampler = MetropolisSampler(
            levels(2), rule=rule, n_chains_per_device=3, reset_chains=True, sweep_size=1
        )
        p = jnp.array([0.3])
        initial = sampler.init_state(projected, p, key=7)
        rows = np.ones((sampler.n_chains, 1), np.int32)
        rows[-3:] = 0
        x = place_sample_batch(jnp.asarray(rows))
        initial = initial.replace(
            sigma=x, log_prob=sampler.log_probability(projected, p, x)
        )
        y, end = sampler.sample(projected, p, state=initial, chain_length=1)
        visits = np.ones((sampler.n_chains, 2), np.int32)
        visits[:-3, 0] = 0
        check_slices(end.rule_state, visits, partitions=sampler.sample_device_count)
        np.testing.assert_array_equal(y, 1)
        assert int(end.n_steps) == sampler.n_chains and int(end.n_accepted) == 0


@pytest.mark.parametrize("constrained", [False, True])
@pytest.mark.parametrize("binary", [False, True])
def test_independent_chain_loop_stays_on_device_without_gathers(constrained, binary):
    if jax.default_backend() != "cpu":
        pytest.skip("checks the CPU executable's collective instructions")
    with execution():
        if binary:
            space = HeterogeneousDiscreteHilbert(
                path_graph(2),
                HeterogeneousLocalSpace(
                    edge_spaces={0: ExplicitLocalSpace((0, 3)), 1: ExplicitLocalSpace((5, -2))}
                ),
            )
        else:
            space = levels(3, 2)
        if constrained:
            space = space.with_constraint(
                CallableDiscreteConstraint(lambda x: x[..., 0] > 0)
            )
        sampler = MetropolisLocal(space, n_chains_per_device=5, sweep_size=2)
        p = jnp.array([0.2, -0.1])
        state = sampler.reset(finite_log, p, key=24)
        executable = (
            jax.jit(
                lambda initial: sampler.sample(
                    finite_log, p, state=initial, chain_length=3
                )
            )
            .lower(state)
            .compile()
        )
        with jax.transfer_guard_device_to_host("disallow_explicit"):
            y, _ = jax.block_until_ready(executable(state))
        assert y.shape == (sampler.n_chains, 3, 2)
        if binary:
            assert np.isin(np.asarray(y)[..., 0], [0, 3]).all()
            assert np.isin(np.asarray(y)[..., 1], [5, -2]).all()
        if constrained:
            assert np.all(np.asarray(y)[..., 0] > 0)
        hlo = executable.as_text()
        assert "callback" not in hlo.lower()
        # Match HLO instructions, excluding comments and names inherited from source code.
        assert not re.search(
            r"= [^\n]*?\s(?:all-gather|all-to-all|all-reduce|collective-permute|reduce-scatter)(?:-start)?\(",
            hlo,
            re.I,
        )


@pytest.mark.parametrize("tensor", [1, 2])
def test_custom_rule_consumes_its_own_typed_key_for_each_chain(tensor):
    if tensor == 2:
        needs_tensor_group()

    def initialize(s, apply, p, k):
        return place_sample_batch(jax.random.split(k, s.n_chains))

    def propose(s, apply, p, state, key, sigma):
        pair = jax.vmap(jax.random.split)(state.rule_state)
        draw = jax.vmap(lambda k: jax.random.randint(k, (), 0, 3))(pair[:, 1])
        return draw[:, None], None, pair[:, 0]

    with execution(tensor=tensor):
        rule = FunctionalRule(propose, init_state_fn=initialize)
        sampler = MetropolisSampler(
            levels(3), rule=rule, n_chains_per_device=7, reset_chains=True, sweep_size=1
        )
        p = jnp.zeros(1)
        initial = sampler.reset(finite_log, p, key=1203)
        samples, end = sampler.sample(finite_log, p, state=initial, chain_length=4)
        seeds = np.asarray(jax.random.key_data(initial.rule_state))
        assert len(np.unique(seeds, axis=0)) == sampler.n_chains
        # Replay each chain alone. A change to key ownership or device order
        # must not silently exchange the histories of two valid chains.
        expected = np.empty((len(seeds), 4, 1), np.int32)
        final_keys = np.empty_like(seeds)
        for i, seed in enumerate(seeds):
            key = jax.random.wrap_key_data(jnp.asarray(seed))
            for step in range(4):
                key, draw = jax.random.split(key)
                expected[i, step, 0] = jax.random.randint(draw, (), 0, 3)
            final_keys[i] = jax.random.key_data(key)
        check_slices(samples, expected, partitions=sampler.sample_device_count)
        check_slices(
            jax.random.key_data(end.rule_state),
            final_keys,
            partitions=sampler.sample_device_count,
        )


@pytest.mark.parametrize("compiled_start", [False, True])
def test_chain_history_preserves_independent_tensor_partitions_inside_each_buffer(
    compiled_start,
):
    needs_tensor_group()
    with execution(tensor=2, mesh_tensor_axis_name="features"):
        layout = NamedSharding(
            sample_mesh(), PartitionSpec(sample_partition_spec(1)[0], "features")
        )

        def initialize(s, apply, p, k):
            values = jnp.zeros((s.n_chains, 4), jnp.int32)
            return jax.lax.with_sharding_constraint(
                jax.device_put(values, layout), layout
            )

        def step(s, apply, p, state, k, x):
            weights = jnp.arange(4, dtype=jnp.int32)
            return 1 - x, None, state.rule_state + x * weights

        rule = FunctionalRule(
            step,
            init_state_fn=initialize,
            reset_fn=lambda s, a, p, state: jnp.zeros_like(state.rule_state),
        )
        sampler = MetropolisSampler(
            levels(2), n_chains_per_device=3, sweep_size=1, rule=rule
        )
        p = jnp.zeros(1)

        def initialize_chains(key):
            return sampler.reset(finite_log, p, key=key)

        init = jax.jit(initialize_chains) if compiled_start else initialize_chains
        initial = init(jax.random.key(431))
        assert initial.rule_state.sharding.is_equivalent_to(layout, 2)
        _, end = jax.jit(
            lambda s: sampler.sample(finite_log, p, state=s, chain_length=3)
        )(initial)
        expected = (1 + np.asarray(initial.sigma)) * np.arange(4)
        assert end.rule_state.sharding.is_equivalent_to(layout, 2)
        check_slices(end.rule_state, expected, partitions=jax.device_count())


@pytest.mark.parametrize("tensor", [1, 2])
def test_global_chain_counts_round_on_independent_groups_and_promote_a_serial_state(
    tensor,
):
    if tensor == 2:
        needs_tensor_group()
    n = jax.device_count() // tensor
    h = levels(3)
    p = jnp.array([0.2])
    with execution(samples=False):
        serial = MetropolisLocal(h, n_chains=2 * n)
        state = serial.reset(finite_log, p, key=22)
    with execution(tensor=tensor):
        with pytest.warns(UserWarning, match="divide evenly"):
            sampler = MetropolisLocal(h, n_chains=n + 1)
        assert sampler.n_chains == 2 * n and sampler.n_chains_per_device == 2
        promoted = sampler.reset(finite_log, p, state=state)
        check_slices(promoted.sigma, np.asarray(state.sigma), partitions=n)
        assert promoted.rng.shape == (n,)
        with pytest.warns(UserWarning, match="samples"):
            result, _ = sampler.sample(
                finite_log, p, state=promoted, n_samples=2 * sampler.n_chains - 1
            )
        assert result.shape == (sampler.n_chains, 2, 1)
