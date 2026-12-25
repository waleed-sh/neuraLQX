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


"""Persistent data must already have the layout required by each repeated call."""

import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax
from neuralqx.driver import VMC
from neuralqx.operator import SumOperator
from neuralqx.sampler import MetropolisLocal
from neuralqx.vqs import VariationalState
from tests.nn.reference import make_model
from tests.operators.reference import matrices
from tests.samplers.reference import levels
from tests.sharding.layouts import execution
from tests.sharding.layouts import needs_tensor_group

pytestmark = [pytest.mark.multidevice, pytest.mark.jaxjit]


def _apply(variables, x):
    w = variables["params"]["w"]
    return (w[x[..., 0]] * variables["scale"]).sum(axis=-1)


def _resident(values):
    for leaf in jax.tree.leaves(values):
        assert leaf.devices() == set(jax.devices())


def _update(driver):
    driver.reset_step()
    stats, update = driver.compute_loss_and_update()
    driver.update_parameters(update)
    return jax.block_until_ready(
        (stats.mean, driver.state.variables, driver.optimizer_state)
    )


@pytest.mark.parametrize(
    "samples,operators,tensor",
    [
        (True, False, False),
        (False, True, False),
        (True, True, False),
        (False, False, True),
        (True, False, True),
        (False, True, True),
        (True, True, True),
    ],
)
def test_forward_estimator_and_adam_do_not_restage_inputs(samples, operators, tensor):
    n = jax.device_count()
    if tensor and (samples or operators):
        needs_tensor_group()
    group = (2 if samples or operators else n) if tensor else 1
    _, _, c = matrices()
    op = SumOperator((c, c), coefficients=(0.5, 0.25))
    width = 2 * n
    params = {"w": jnp.arange(3 * width, dtype=jnp.float32).reshape(3, width) * 0.001}
    with execution(samples=samples, operators=operators, tensor=group):
        state = VariationalState(
            MetropolisLocal(c.hilbert, n_chains=2 * n, sweep_size=2),
            apply_fn=_apply,
            expects_variables=True,
            parameters=params,
            model_state={"scale": jnp.ones(width)},
            n_samples=8 * n,
            n_discard_per_chain=2,
            seed=18,
            chunk_size=4,
        )
        local = operators and not (samples or tensor)

        def check_inputs():
            if local:
                assert all(
                    len(x.devices()) == 1 for x in jax.tree.leaves(state.variables)
                )
            else:
                _resident((state.variables, state.machine_pow))

        check_inputs()
        state.parameters = jax.device_get(params)
        state.model_state = {"scale": np.ones(width, dtype=np.float32)}
        check_inputs()
        assert state.parameters["w"].sharding.is_fully_replicated != tensor
        driver = VMC(op, optax.adam(0.001), variational_state=state)
        driver.optimizer_state = jax.device_get(driver.optimizer_state)
        _resident(driver.optimizer_state)
        if local:
            assert driver.optimizer_state[0].mu["w"].sharding.is_fully_replicated
        else:
            assert (
                driver.optimizer_state[0].mu["w"].sharding
                == state.parameters["w"].sharding
            )
        batch = state.samples.reshape(-1, 1)
        evaluate = jax.jit(state.apply_variables_kernel)
        expected = np.asarray(params["w"]).sum(-1)[np.asarray(batch[:, 0])]
        jax.block_until_ready(evaluate(state.variables, batch))
        jax.block_until_ready(state.expect_and_grad(op))
        with jax.transfer_guard_device_to_device("disallow"):
            before = jax.block_until_ready(evaluate(state.variables, batch))
            jax.block_until_ready(state.expect_and_grad(op))
            _update(driver)
            _update(driver)
        np.testing.assert_allclose(before, expected, rtol=2e-6)
        check_inputs()
        _resident(driver.optimizer_state)
        if local:
            assert driver.optimizer_state[0].mu["w"].sharding.is_fully_replicated
        else:
            assert (
                driver.optimizer_state[0].mu["w"].sharding
                == state.parameters["w"].sharding
            )
        assert int(driver.optimizer_state[0].count) == 2


@pytest.mark.parametrize("operator_only", [False, True])
def test_graph_state_survives_transfer_and_checkpoint(tmp_path, operator_only):
    n = jax.device_count()
    with execution(samples=not operator_only, operators=operator_only):

        def check_variables(variables):
            if operator_only:
                for leaf in jax.tree.leaves(variables):
                    assert len(leaf.devices()) == 1, (leaf.shape, leaf.sharding)
            else:
                _resident(variables)

        state = VariationalState(
            MetropolisLocal(levels(2, 4), n_chains=n),
            make_model("gnn", mode="off"),
            n_samples=2 * n,
            seed=8,
        )
        state.variables = jax.device_get(state.variables)
        state.transfer_weights(parameters=jax.device_get(state.parameters))
        check_variables(state.variables)
        batch = state.samples.reshape(-1, 4)
        forward = jax.jit(state.apply_variables_kernel)
        expected = forward(state.variables, batch)
        path = tmp_path / "resident.nqx"
        state.save(path, include_samples=True)
        recovered = VariationalState.from_file(path)
        check_variables((recovered.variables, recovered.samples))
        with jax.transfer_guard_device_to_device("disallow"):
            actual = jax.block_until_ready(
                jax.jit(recovered.apply_variables_kernel)(recovered.variables, batch)
            )
        np.testing.assert_allclose(actual, expected, rtol=2e-6, atol=1e-6)


def test_replaced_arrays_and_traced_coefficients_are_never_stale():
    from neuralqx.jax.sharding.placement import cached_array
    from neuralqx.jax.sharding.placement import place_operands
    from neuralqx.jax.sharding.placement import replica_layout
    from neuralqx.vqs.estimators.operators import discrete_linear_terms

    _, _, c = matrices()
    with execution(operators=True):
        layout = replica_layout()
        op = SumOperator((c, c), coefficients=(1.0, -0.5))

        def weights(values):
            terms = discrete_linear_terms(op.replace(coefficients=values))
            return jnp.stack([t.coefficient for t in terms])

        first = op.coefficients
        second = first.at[0].set(-3)
        _resident(place_operands(op, layout))
        for values in (first, second, first):
            np.testing.assert_array_equal(weights(values), values)
        jac = jax.jit(jax.jacfwd(weights))(second)
        np.testing.assert_array_equal(jac, np.eye(2))
        external = np.asarray([1.0, 2.0])
        np.testing.assert_array_equal(place_operands(external, layout), external)
        external[0] = 7.0
        np.testing.assert_array_equal(place_operands(external, layout), external)
        placed = place_operands(first, layout)
        assert placed is place_operands(first, layout)
        assert placed is place_operands(placed, layout)

        def transformed(data, layout):
            return place_operands(data + 1, layout)

        cached_array(first, layout, transformed).delete()
        np.testing.assert_array_equal(
            cached_array(first, layout, transformed), first + 1
        )


def test_direct_sampler_and_user_supplied_batches():
    from neuralqx.sampler import ImportanceSampling
    from neuralqx.sampler import MetropolisExchange
    from tests.samplers.reference import log_model

    n = jax.device_count()
    with execution():
        h = levels(2, 4)
        sampler = MetropolisExchange(
            h, clusters=[(0, 1), (2, 3)], n_chains=2 * n, sweep_size=1
        )
        p = jnp.arange(4, dtype=jnp.float64) / 100
        start = sampler.reset(log_model, p, key=8)
        end, _ = sampler.sample_next(log_model, p, start)
        expected, _ = sampler.sample(log_model, p, state=end, chain_length=2)
        with jax.transfer_guard_device_to_device("disallow"):
            start = sampler.reset(log_model, p, state=start)
            end, _ = sampler.sample_next(log_model, p, start)
            batch, _ = sampler.sample(log_model, p, state=end, chain_length=2)
        np.testing.assert_array_equal(batch, expected)
        state = VariationalState(
            MetropolisLocal(
                h,
                n_chains=2 * n,
                importance_sampling=ImportanceSampling(exponent=1.5, adaptive=False),
            ),
            apply_fn=log_model,
            parameters=p,
            n_samples=4 * n,
            seed=13,
        )
        for length in (2 * n, 2 * n + 1):
            values = jnp.zeros((length, 4), dtype=h.dtype)
            density = jnp.zeros(length)
            state.set_samples(values, log_density=density)
            _resident((state.samples, state._sample_measure))
            assert state.samples.sharding.is_fully_replicated == (length % n != 0)
            with jax.transfer_guard_device_to_device("disallow"):
                logs = state.log_value(values)
                direct = state.apply(values)
            np.testing.assert_allclose(logs, direct)


@pytest.mark.parametrize("configured", [True, False])
def test_explicit_sampling_and_operator_overrides(configured):
    from neuralqx.operator import Squared

    _, _, c = matrices()
    n = jax.device_count()
    with execution(samples=configured, operators=False):
        params = {"w": jnp.arange(12, dtype=jnp.float32).reshape(3, 4) * 0.001}
        state = VariationalState(
            MetropolisLocal(c.hilbert, n_chains=n),
            apply_fn=_apply,
            expects_variables=True,
            parameters=params,
            model_state={"scale": jnp.ones(4)},
            n_samples=4 * n,
            seed=81,
        )
        source = jnp.arange(4 * n).reshape(n, 4, 1) % 3
        ops = (SumOperator((c, c), coefficients=(0.5, 0.25)), (Squared(c), Squared(c)))
        for op in ops:
            opts = dict(
                samples=source,
                operator_sharding=True,
                operator_streaming=True,
                operator_streaming_chunk_size=3,
            )
            reference = state.expect_and_grad(
                op, **{**opts, "operator_sharding": False}
            )
            jax.block_until_ready(state.local_estimators(op, **opts).data)
            jax.block_until_ready(state.expect_and_grad(op, **opts))
            with jax.transfer_guard_device_to_device("disallow"):
                jax.block_until_ready(state.local_estimators(op, **opts).data)
                actual = jax.block_until_ready(state.expect_and_grad(op, **opts))
            np.testing.assert_allclose(actual[0].mean, reference[0].mean, atol=1e-6)
            np.testing.assert_allclose(actual[1]["w"], reference[1]["w"], atol=3e-6)


def test_operator_workers_reuse_updates_without_keeping_dead_variables():
    import gc
    import weakref

    from neuralqx.jax.sharding.placement import local_model_view
    from neuralqx.jax.sharding.placement import place_operands
    from neuralqx.jax.sharding.placement import place_operator
    from neuralqx.jax.sharding.placement import replica_layout

    with execution(samples=False, operators=True):
        workers = replica_layout()
        updated = jax.device_put(jnp.arange(12.0), workers)
        local = local_model_view(updated, workers)
        assert len(local.devices()) == 1
        with jax.transfer_guard_device_to_device("disallow_explicit"):
            assert place_operands(local, workers) is updated
        reference = weakref.ref(updated)
        del local, updated
        gc.collect()
        assert reference() is None

        _, _, original = matrices()
        bound = place_operator(original, workers)
        assert bound is place_operator(original, workers)
        different = original.replace(matrix=original.matrix * 2)
        np.testing.assert_array_equal(
            place_operator(different, workers).matrix, 2 * bound.matrix
        )
        source = weakref.ref(original)
        del original
        gc.collect()
        assert source() is None
