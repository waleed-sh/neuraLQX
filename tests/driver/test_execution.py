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


"""Check accepted-step accounting, state-local preconditioners and safe retry of joint updates."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import optax
import pytest

import jax
from neuralqx.driver import VMC
from neuralqx.driver import MultiVMCDriver
from neuralqx.driver.optim import cast_gradient_like_parameters
from neuralqx.utils.stats import Stats
from tests.operators.reference import levels


@pytest.mark.jaxjit
def test_new_vmc_seed_reuses_sampler_estimator_and_update_without_host_reads():
    from flax import linen

    from neuralqx.sampler import MetropolisLocal
    from neuralqx.vqs import VariationalState
    from tests.operators.reference import MatrixRows

    class Model(linen.Module):
        @linen.compact
        def __call__(self, x):
            weights = self.param("amplitudes", linen.initializers.zeros, (3,))
            return weights[x[..., 0].astype(jnp.int32)]

    h = levels()
    matrix = jnp.array(
        [[1.0, 0.0, 0.2], [0.0, -0.5, 0.0], [0.2, 0.0, 0.0]], jnp.float32
    )
    tx = optax.sgd(0.01)

    def build(seed):
        state = VariationalState(
            MetropolisLocal(h, n_chains=8),
            Model(),
            parameters={"amplitudes": jnp.array([0.1, 0.2, -0.3], jnp.float32)},
            n_samples=256,
            n_discard_per_chain=3,
            sampler_seed=seed,
        )
        return VMC(MatrixRows(h, matrix, hermitian=True), tx, variational_state=state)

    def step(driver):
        driver.reset_step()
        stats, gradient = driver.compute_loss_and_update()
        batch = driver.state.samples
        driver.update_parameters(gradient)
        return jax.block_until_ready((batch, stats.mean, driver.state.parameters))

    first = step(build(23))
    # Do not let a warm-up call on the fresh instance hide a cache miss.
    # The entire driver step must be safe while device reads are forbidden.
    with jax.no_tracing():
        second, replay = build(59), build(23)
        with jax.transfer_guard_device_to_host("disallow_explicit"):
            repeated = step(replay)
            changed = step(second)
            step(second)
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(repeated), strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], changed[0])


class QuadraticState:
    """One exact, differentiable energy and a distinguishable observation batch."""

    def __init__(self, h, start):
        self.hilbert = h
        self.parameters = {"x": jnp.asarray(float(start))}
        self.samples = jnp.array([[start]])
        self.sampler_state = SimpleNamespace(acceptance=0.625)
        self.resets = 0

    def reset(self):
        self.resets += 1

    def expect(self, op):
        x = self.parameters["x"]
        return Stats(x**2, x**2 / 4, abs(x) / 10, jnp.asarray(10 + self.samples[0, 0]))

    def expect_and_grad(self, op):
        return self.expect(op), {"x": 2 * self.parameters["x"]}


@pytest.fixture
def problem():
    h = levels()
    states = [QuadraticState(h, start) for start in (2, 5)]
    return SimpleNamespace(hilbert=h), states


def test_preconditioner_receives_own_state_current_samples_and_accepted_step(problem):
    h, states = problem
    visits = []

    def scale(state, gradient, *, step, samples):
        assert samples is state.samples
        visits.append((states.index(state), step))
        return {"x": gradient["x"] / samples[0, 0]}

    driver = MultiVMCDriver(
        h,
        optax.sgd(0.1),
        variational_states=states,
        preconditioner=scale,
        orthogonality_strength=0.0,
        loss_name="H",
    )
    output = driver.run(2, obs={7: h})
    assert visits == [(0, 0), (1, 0), (0, 1), (1, 1)]
    assert [s.resets for s in states] == [2, 2]
    first = output[0]
    assert set(first) == {"H", "H/state_0", "H/state_1", "wallclock", 7}
    np.testing.assert_array_equal([v.mean for v in first[7]], [4, 25])
    np.testing.assert_allclose(first["H"].variance, 29 / 4)
    np.testing.assert_allclose(first["H"].error_of_mean, np.hypot(0.2, 0.5), atol=1e-6)
    assert int(first["H"].n_samples) == 12 and np.isnan(first["H"].r_hat)
    np.testing.assert_allclose(
        [s.parameters["x"] for s in states], [1.62, 4.608], atol=1e-6
    )


@pytest.mark.parametrize(
    "steps,stride,labels,count",
    [(0, 1, [], 0), (3, 1, [0, 1, 2], 3), (4, 2, [0, 2], 4), (5, 2, [0, 2, 4], 6)],
)
def test_single_driver_iterator_groups_and_continues_from_last_accepted_step(
    problem, steps, stride, labels, count
):
    h, (state, _) = problem
    d = VMC(h, optax.sgd(0.125), variational_state=state)
    assert list(d.iter(steps, step_size=stride)) == labels
    assert d.step_count == state.resets == count
    np.testing.assert_allclose(state.parameters["x"], 2 * (0.75**count), atol=1e-6)
    assert list(d.iter(1)) == [count]
    assert f"step_count={count + 1}" in repr(d)
    assert (
        d.estimate() == {} and d.estimate({3: h})[3].mean == state.parameters["x"] ** 2
    )
    for args in [(-1, 1), (2, 0)]:
        with pytest.raises(ValueError):
            list(d.iter(args[0], step_size=args[1]))


def test_profile_snapshot_does_not_refresh_samples_and_run_retains_only_requested_records(
    problem,
):
    h, (state, _) = problem
    d = VMC(h, optax.sgd(0.1), variational_state=state)
    assert d.energy is None and d.logger is None
    d.run(1)
    assert d.history == []
    history = d.run(1, store_history=True)
    assert history[0]["acceptance"] == 0.625 and "wallclock" in history[0]
    assert history[0][d.loss_name] is d.energy
    assert any(v is state.parameters for v, _ in d._profile_completion_values()[0])
    assert state.resets == 2


@pytest.mark.jaxjit
@pytest.mark.parametrize("adaptive", [False, True])
def test_acceptance_logging_preserves_the_gradient_batch_and_sampling_trajectory(
    adaptive,
):
    from neuralqx.callbacks import Callback
    from neuralqx.sampler import ImportanceSampling
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.utils.io.logging import RuntimeLogger
    from neuralqx.vqs import VariationalState
    from tests.operators.reference import MatrixRows

    from .reference import table_log

    h = levels(3)
    operator = MatrixRows(
        h,
        jnp.array([[1.0, -0.4, 0.0], [-0.4, 2.0, -0.2], [0.0, -0.2, 3.0]]),
        hermitian=True,
    )

    def make_state():
        sampler = MetropolisLocal(
            h,
            n_chains=4,
            importance_sampling=(
                ImportanceSampling(update_every=1) if adaptive else None
            ),
        )
        return VariationalState(
            sampler,
            apply_fn=table_log,
            parameters={"table": jnp.array([[0.2], [-0.7], [0.4]])},
            n_samples=64,
            n_discard_per_chain=4,
            sampler_seed=17,
        )

    observed, reference = make_state(), make_state()
    batch = {}

    def capture_batch(state, gradient, *, step, samples):
        batch.update(
            samples=samples,
            measure=state.sample_measure,
            sampler_state=state._sampler_state,
        )
        return gradient

    class ObserveBatch(Callback):
        requires_log_data = True

        def update_computed(self, context):
            state = context.state
            assert state.samples is batch["samples"]
            assert state.sample_measure is batch["measure"]
            assert state._sampler_state is batch["sampler_state"]
            assert float(context.log_data["acceptance"]) == pytest.approx(
                float(batch["sampler_state"].acceptance)
            )
            assert 0 < float(state.sampling_ess) <= state.n_samples + 1e-5
            if adaptive:
                assert state.sample_measure.batch_id == context.step + 1

    driver = VMC(
        operator,
        optax.sgd(0.01),
        variational_state=observed,
        preconditioner=capture_batch,
    )
    plain = VMC(operator, optax.sgd(0.01), variational_state=reference)
    driver.run(3, callbacks=ObserveBatch(), logger=RuntimeLogger(), store_history=False)
    list(plain.iter(3))
    for actual, expected in zip(
        jax.tree.leaves(observed.parameters),
        jax.tree.leaves(reference.parameters),
        strict=True,
    ):
        np.testing.assert_array_equal(actual, expected)
    for actual, expected in zip(
        jax.tree.leaves(observed._sampler_state),
        jax.tree.leaves(reference._sampler_state),
        strict=True,
    ):
        if jax.dtypes.issubdtype(actual.dtype, jax.dtypes.prng_key):
            actual, expected = jax.random.key_data(actual), jax.random.key_data(
                expected
            )
        np.testing.assert_array_equal(actual, expected)


def test_cast_update_retains_real_and_complex_parameter_dtypes():
    params = {"r": jnp.zeros(2, jnp.float32), "z": [jnp.zeros(2, jnp.complex64)]}
    update = jax.tree.map(lambda v: jnp.array([2 - 1j, 3 + 4j]), params)
    result = jax.jit(cast_gradient_like_parameters)(update, params)
    np.testing.assert_array_equal(result["r"], [2.0, 3.0])
    np.testing.assert_array_equal(result["z"][0], [2 - 1j, 3 + 4j])
    assert (
        result["r"].dtype == params["r"].dtype
        and result["z"][0].dtype == params["z"][0].dtype
    )


def test_driver_callback_aliases_and_logger_finalize_on_early_stop(problem):
    from neuralqx import callbacks
    from neuralqx.driver import StopRun
    from neuralqx.driver import callbacks as driver_callbacks
    from neuralqx.utils.io.logging import AbstractLogger

    for name in driver_callbacks.__all__:
        assert getattr(driver_callbacks, name) is getattr(callbacks, name)
    h, (state, _) = problem
    driver = VMC(h, optax.sgd(0.1), variational_state=state)
    records = []

    class Log(AbstractLogger):
        def __call__(self, step, record, state, *, driver):
            records.append(
                ("step", step, driver.step_count, float(record["Constraint"].mean))
            )

        def flush(self, state, *, driver):
            records.append(("flush", driver.step_count))

    with pytest.raises(ValueError, match="either"):
        driver.run(1, callback=[], callbacks=[])

    class StopAfterOne(callbacks.Callback):
        def step_started(self, context):
            if context.step == 1:
                raise StopRun()

    driver.run(5, callbacks=StopAfterOne(), logger=Log(), show_progress=True)
    assert records == [("step", 0, 1, 4.0), ("flush", 1)]


def test_joint_driver_requires_independent_state_objects(problem):
    h, (state, _) = problem
    with pytest.raises(ValueError, match="distinct"):
        MultiVMCDriver(h, optax.sgd(0.1), variational_states=[state, state])


def test_joint_states_must_share_a_basis_even_for_a_hilbert_agnostic_observable(
    problem,
):
    _, (first, _) = problem
    second = QuadraticState(levels(2), 3)
    with pytest.raises(ValueError, match="same Hilbert space"):
        MultiVMCDriver(object(), optax.sgd(0.1), variational_states=(first, second))


@pytest.mark.jaxjit
@pytest.mark.parametrize("fault", ["too-few", "too-many", "wrong-tree"])
def test_failed_joint_update_leaves_all_parameters_and_optimizer_histories_ready_for_retry(
    problem, fault
):
    h, states = problem
    d = MultiVMCDriver(
        h,
        optax.sgd(0.1, momentum=0.8),
        variational_states=states,
        orthogonality_strength=0.0,
    )
    _, good = d.compute_loss_and_update()
    invalid = {
        "too-few": good[:1],
        "too-many": [*good, good[0]],
        "wrong-tree": [good[0], {"wrong": good[1]["x"]}],
    }[fault]
    histories = d.optimizer_states
    with pytest.raises((TypeError, ValueError)):
        d.update_parameters(invalid)
    np.testing.assert_allclose([s.parameters["x"] for s in states], [2, 5])
    assert d.optimizer_states is histories
    d.update_parameters(good)
    np.testing.assert_allclose(
        [s.parameters["x"] for s in states], [1.6, 4.0], atol=1e-6
    )


@pytest.mark.jaxjit
def test_restored_sampler_adam_and_sr_warm_start_replay_training(tmp_path):
    """Continue a scheduled, warm-started solve from independently restored data."""
    from neuralqx.optimizer import SR
    from neuralqx.optimizer import solver
    from neuralqx.sampler import MetropolisLocal
    from neuralqx.utils.io.serialization import load_pytree
    from neuralqx.utils.io.serialization import save_pytree
    from neuralqx.vqs import VariationalState
    from tests.operators.reference import MatrixRows

    from .reference import table_log

    h = levels(3)
    observable = MatrixRows(h, jnp.diag(jnp.array([0.25, 1.0, -0.75])), hermitian=True)

    def driver(seed):
        state = VariationalState(
            MetropolisLocal(h, n_chains=1),
            apply_fn=table_log,
            parameters={"table": jnp.array([[0.2], [-0.3], [0.4]])},
            n_samples=128,
            sampler_seed=seed,
        )
        preconditioner = SR(
            solver=solver.cg(tol=1e-6),
            diag_shift=0.1,
            diag_scale=lambda t: 0.4 / (t + 1),
            mode="real",
        )
        return VMC(
            observable,
            optax.adam(0.01),
            variational_state=state,
            preconditioner=preconditioner,
        )

    original = driver(71)
    list(original.iter(2))
    state_path = original.state.save(tmp_path / "state", include_samples=False)
    # A variational-state file owns the chain and wavefunction. Training
    # continuation additionally needs the schedule position, Adam moments
    # and initial Krylov direction, which we explicitly save as a second tree.
    run_path = save_pytree(
        tmp_path / "training",
        {
            "step": jnp.asarray(original.step_count),
            "adam": original.optimizer_state,
            "warm_start": original.preconditioner.x0,
        },
    )
    restored = driver(19)
    restored.state.load(state_path)
    run = load_pytree(
        run_path,
        {
            "step": jnp.asarray(0),
            "adam": restored.optimizer_state,
            "warm_start": jax.tree.map(jnp.zeros_like, restored.state.parameters),
        },
    )
    restored._step_count = int(run["step"])
    restored.optimizer_state = run["adam"]
    restored.preconditioner.x0 = run["warm_start"]

    def trajectory_point(engine):
        return (
            engine.energy,
            engine.state.parameters,
            engine.optimizer_state,
            engine.preconditioner.x0,
            engine.state.sampler_state.sigma,
            jax.random.key_data(engine.state.sampler_state.rng),
        )

    for _ in range(3):
        assert list(restored.iter(1)) == list(original.iter(1))
        actual, expected = trajectory_point(restored), trajectory_point(original)
        assert jax.tree.structure(actual) == jax.tree.structure(expected)
        for a, b in zip(
            jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True
        ):
            np.testing.assert_array_equal(a, b)
