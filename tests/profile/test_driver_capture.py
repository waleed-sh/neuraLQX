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


"""Automatic VMC capture, detail filtering, naming, and numerical invariance."""

import gzip
import json

import numpy as np
import optax
import pytest

import jax
import neuralqx as nqx
from neuralqx.callbacks import Callback
from neuralqx.callbacks import CallbackControl
from neuralqx.driver import MultiVMCDriver
from neuralqx.profile import ProfileOptions
from neuralqx.profile import Profiler
from neuralqx.profile import Schedule
from neuralqx.profile import _state
from neuralqx.profile._instrumentation import region


@pytest.fixture(autouse=True)
def restore_profile_configuration():
    before = {
        key: value
        for key, value in nqx.config.snapshot().items()
        if key == "profile" or key.startswith("profile_")
    }
    yield
    for key, value in before.items():
        nqx.config.set(key, value)
    assert _state.active is None


def setup_capture(tmp_path, detail="summary", level="basic"):
    nqx.config.profile = True
    nqx.config.profile_detail = detail
    nqx.config.profile_level = level
    nqx.config.profile_output_dir = str(tmp_path)
    nqx.config.profile_run_id = ""


def events(result):
    with gzip.open(result.trace_path, "rt") as stream:
        return json.load(stream)["traceEvents"]


def application_events(result):
    return [
        event
        for event in events(result)
        if event.get("cat", "").startswith("neuralqx.") and event.get("ph") == "X"
    ]


def problem(trace_calls=None):
    seed, sites, samples, chains = 42, 3, 8, 2
    import jax.numpy as jnp
    import optax

    import jax
    import neuralqx as nqx
    from neuralqx.operator import ComputationalOperator
    from neuralqx.utils.struct import field

    class IsingTerm(ComputationalOperator):
        """One diagonal or transverse contribution to a periodic Ising chain."""

        transverse: bool = field(static=True)
        """Whether this term flips spins instead of evaluating nearest neighbours."""

        @property
        def max_conn_size(self):
            """Number of padded connections per sampled state."""
            return self.hilbert.size if self.transverse else 1

        @property
        def is_hermitian(self):
            """Both real Ising contributions are Hermitian."""
            return True

        @property
        def dtype(self):
            """Single-precision matrix-element dtype."""
            return jnp.dtype(jnp.float32)

        @property
        def adjoint(self):
            """Return this Hermitian operator."""
            return self

        def _get_conn_padded_kernel(self, state):
            if trace_calls is not None and isinstance(state, jax.core.Tracer):
                trace_calls.append("connectivity")
            if self.transverse:
                flip = jnp.eye(self.hilbert.size, dtype=bool)
                return jnp.where(flip, -state[None], state[None]), -jnp.ones(
                    self.hilbert.size
                )
            value = jnp.sum(state * jnp.roll(state, -1)).astype(self.dtype)
            return state[None], value[None]

    def init(key, shape, dtype):
        del dtype
        return {"w": 0.03 * jax.random.normal(key, (shape[-1], 2 * shape[-1]))}

    def apply(parameters, states):
        if trace_calls is not None and isinstance(states, jax.core.Tracer):
            trace_calls.append("network")
        hidden = states.astype(jnp.float32) @ parameters["w"]
        return jnp.sum(jnp.log(jnp.cosh(hidden)), axis=-1)

    graph = nqx.graph.Graph(
        [((i, 0, 0), ((i + 1) % sites, 0, 0)) for i in range(sites)], is_planar=True
    )
    hilbert = nqx.hilbert.HomogeneousDiscreteHilbert(
        graph, nqx.hilbert.LocalRange(-1, 2, 2)
    )
    sampler = nqx.sampler.MetropolisLocal(hilbert, n_chains=chains, machine_pow=2.0)
    state = nqx.vqs.VariationalState(
        sampler=sampler,
        apply_fn=apply,
        init_fn=init,
        n_samples=samples,
        n_discard_per_chain=4,
        seed=seed,
        sampler_seed=seed + 1,
    )
    terms = [IsingTerm(hilbert, transverse=False), IsingTerm(hilbert, transverse=True)]
    return nqx.driver.VMC(terms, optax.adam(0.01), variational_state=state)


@pytest.mark.parametrize("detail", ["summary", "detailed", "developer"])
def test_modes_preserve_numerics_and_add_nested_regions(tmp_path, detail):
    nqx.config.profile = False
    reference = problem()
    reference.run(2, store_history=False)
    setup_capture(tmp_path, detail)
    driver = problem()
    driver.run(2, store_history=False)
    np.testing.assert_array_equal(
        driver.state.parameters["w"], reference.state.parameters["w"]
    )
    np.testing.assert_array_equal(driver.energy.mean, reference.energy.mean)
    records = application_events(driver.profile_result)
    names = {event["name"] for event in records}
    assert {
        "vmc.step",
        "sampling",
        "gradient",
        "preconditioner",
        "optimizer.update",
    } <= names
    steps = [event for event in records if event["name"] == "vmc.step"]
    assert [event["args"]["step"] for event in steps] == [0, 1]
    assert ("sampling.collect" in names) == (detail != "summary")
    assert ("vmc.reset" in names) == (detail == "developer")
    assert ("sampler.chain_dispatch" in names) == (detail == "developer")
    if detail != "summary":
        for index in (0, 1):
            assert any(
                name.startswith(f"operator[{index}]/IsingTerm/") for name in names
            )
        assert "operators.shared_network" in names
    for event in records:
        if event["name"] in {
            "sampling",
            "gradient",
            "preconditioner",
            "optimizer.update",
        }:
            assert any(
                step["ts"] <= event["ts"]
                and event["ts"] + event["dur"] <= step["ts"] + step["dur"] + 0.01
                for step in steps
            )


def test_disabled_run_opens_no_collector_or_output(tmp_path, monkeypatch):
    setup_capture(tmp_path)
    nqx.config.profile = False

    def forbidden(*args, **kwargs):
        pytest.fail("Disabled runs must not start or snapshot a profiler")

    monkeypatch.setattr(Profiler, "start", forbidden)
    monkeypatch.setattr(ProfileOptions, "from_config", forbidden)
    driver = problem()
    driver.run(1, store_history=False)
    assert driver.profile_result is None
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("level", ["basic", "off", "trace"])
def test_automatic_capture_uses_selected_collector_without_recompilation(
    tmp_path, monkeypatch, level
):
    trace_calls = []
    driver = problem(trace_calls)
    driver.run(2, store_history=False)
    warmed = tuple(trace_calls)
    assert {"network", "connectivity"} <= set(warmed)
    setup_capture(tmp_path, "developer", level)
    if level != "trace":

        def forbidden(*args, **kwargs):
            pytest.fail("Basic capture must not start a native collector")

        monkeypatch.setattr(jax.profiler, "start_trace", forbidden)
    driver.run(2, store_history=False)
    records = events(driver.profile_result)
    assert any(event.get("name") == "gradient" for event in records)
    assert any(
        event.get("name") == "vmc.step" and event.get("cat") != "neuralqx.driver"
        for event in records
    ) == (level == "trace")
    assert bool(list(driver.profile_result.run_dir.rglob("*.xplane.pb"))) == (
        level == "trace"
    )
    assert tuple(trace_calls) == warmed


def test_borrowed_session_advances_schedule_without_per_call_fences(
    tmp_path, monkeypatch
):
    driver = problem()
    driver.run(1, store_history=False)
    waits = []
    original = jax.block_until_ready

    def wait(value):
        waits.append(value)
        return original(value)

    monkeypatch.setattr(jax, "block_until_ready", wait)
    setup_capture(tmp_path, "developer")
    with Profiler(
        tmp_path,
        options=ProfileOptions(level="basic", detail="developer"),
        schedule=Schedule(wait=1, warmup=0, active=2),
    ) as capture:
        driver.run(4, store_history=False)
        assert _state.active is capture
        assert capture._step == 4
    assert len(waits) == 2
    records = application_events(capture.result)
    assert [
        event["args"]["iteration"] for event in records if event["name"] == "vmc.step"
    ] == [
        1,
        2,
    ]
    assert driver.profile_result is None


def test_rejected_updates_advance_attempt_index_and_callbacks_are_named(tmp_path):
    class Reject(Callback):
        def update_computed(self, context):
            return CallbackControl.skip_parameter_update()

    setup_capture(tmp_path, "detailed")
    driver = problem()
    driver.run(2, callbacks=Reject(), obs={"magnetization": driver.hamiltonian[0]})
    records = application_events(driver.profile_result)
    steps = [event["args"] for event in records if event["name"] == "vmc.step"]
    assert [(item["step"], item["iteration"]) for item in steps] == [(0, 0), (0, 1)]
    names = {event["name"] for event in records}
    assert "callback[0]/Reject/update_computed" in names
    assert "callbacks.run_finished" in names
    assert "observable/magnetization" in names


def test_failure_still_exports_and_preserves_application_error(tmp_path):
    class Fail(Callback):
        def step_finished(self, context):
            raise LookupError("application failed")

    setup_capture(tmp_path, "detailed")
    driver = problem()
    with pytest.raises(LookupError, match="application failed"):
        driver.run(1, callbacks=Fail())
    names = {event["name"] for event in application_events(driver.profile_result)}
    assert {"callbacks.run_failed", "callbacks.run_finished"} <= names
    assert _state.active is None


@pytest.mark.parametrize("workload_fails", [False, True])
def test_driver_step_failure_preserves_both_workload_and_profiler_diagnostics(
    tmp_path, monkeypatch, workload_fails
):
    class Fail(Callback):
        def step_started(self, context):
            raise ArithmeticError("singular update")

    def failed_step(*, wait_for):
        raise RuntimeError("completion failed")

    driver = problem()
    with Profiler(tmp_path, level="basic") as session:
        monkeypatch.setattr(session, "step", failed_step)
        if workload_fails:
            with pytest.raises(ArithmeticError, match="singular update") as failure:
                driver.run(1, callbacks=Fail(), store_history=False)
            assert any("completion failed" in note for note in failure.value.__notes__)
        else:
            with pytest.raises(RuntimeError, match="completion failed"):
                driver.run(1, store_history=False)
    assert any(e.get("name") == "vmc.step" for e in application_events(session.result))


def test_standalone_iterator_leaves_driver_automatic_capture_to_bounded_runs(tmp_path):
    setup_capture(tmp_path)
    driver = problem()
    assert len(list(driver.iter(1))) == 1
    assert _state.active is None and not list(tmp_path.iterdir())


def test_multistate_regions_keep_state_and_pair_indices(tmp_path):
    first, second = problem(), problem()
    driver = MultiVMCDriver(
        first.hamiltonian,
        optax.sgd(0.01),
        variational_states=(first.state, second.state),
    )
    setup_capture(tmp_path)
    driver.run(1, store_history=False)
    names = {event["name"] for event in application_events(driver.profile_result)}
    assert {
        "state[0]",
        "state[1]",
        "orthogonality[0,1]",
        "state[0]/update",
        "state[1]/update",
    } <= names


def test_iterator_borrows_without_leaking_an_open_iteration(tmp_path):
    driver = problem()
    with Profiler(tmp_path, level="basic") as capture:
        iterator = driver.iter(3)
        next(iterator)
        with region("outside_iteration"):
            pass
        iterator.close()
    records = application_events(capture.result)
    step = next(event for event in records if event["name"] == "vmc.step")
    outside = next(
        event
        for event in events(capture.result)
        if event.get("name") == "outside_iteration"
    )
    assert outside["ts"] >= step["ts"] + step["dur"] - 0.01


def test_compiled_sampler_names_survive_caching_without_mode_retracing():
    from neuralqx.sampler.metropolis.kernel import sample_chain

    driver = problem()
    state = driver.state
    apply, variables = state._sampling_inputs()
    traces = []

    @jax.jit
    def chain(sampler_state):
        traces.append(True)
        return sample_chain(state.sampler, apply, variables, sampler_state, 2)

    sampler_state = state.sampler_state
    lowered = chain.lower(sampler_state)
    text = lowered.as_text(debug_info=True)
    for name in (
        "sampling.proposal",
        "sampling.model_probability",
        "sampling.acceptance",
    ):
        assert name in text
    for detail in ("summary", "detailed", "developer"):
        nqx.config.profile_detail = detail
        jax.block_until_ready(chain(sampler_state))
    assert len(traces) == 1


def test_repeated_operator_instances_keep_distinct_indices(tmp_path):
    driver = problem()
    term = driver.hamiltonian[1]
    driver.hamiltonian = [term, driver.hamiltonian[0], term]
    setup_capture(tmp_path, "detailed")
    driver.run(1, store_history=False)
    names = {event["name"] for event in application_events(driver.profile_result)}
    for index in (0, 1, 2):
        assert any(name.startswith(f"operator[{index}]/IsingTerm/") for name in names)


def test_native_annotation_cleanup_keeps_original_exception(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from neuralqx.profile._instrumentation import _Region

    class BrokenNative:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            raise RuntimeError("native close failed")

    collector = SimpleNamespace(annotation=lambda *args, **kwargs: BrokenNative())
    owner = SimpleNamespace(_recording_window=SimpleNamespace(collector=collector))
    with Profiler(tmp_path, level="basic"):
        with pytest.raises(LookupError, match="application failed") as raised:
            with _Region(owner, "failure", "neuralqx.test", None):
                raise LookupError("application failed")
    assert any("native close failed" in note for note in raised.value.__notes__)


def test_driver_preserves_lazy_sampling_order(tmp_path, monkeypatch):
    from neuralqx.vqs import VariationalState
    from neuralqx.vqs.expectation import forces

    driver = problem()
    checked = []
    original_check = forces.machine_pow_is_two
    original_sample = VariationalState.sample

    def check(value):
        checked.append(True)
        return original_check(value)

    def sample(state):
        assert checked, "Sampling must follow the estimator's existing scalar checks"
        return original_sample(state)

    monkeypatch.setattr(forces, "machine_pow_is_two", check)
    monkeypatch.setattr(VariationalState, "sample", sample)
    setup_capture(tmp_path, "developer")
    driver.run(1, store_history=False)


def test_independent_observables_survive_log_replacement_without_waiting(monkeypatch):
    from types import SimpleNamespace

    from neuralqx.profile._driver import _Completion

    class PendingArray:
        ready = False

        def is_ready(self):
            return self.ready

        def block_until_ready(self):
            pytest.fail("Retaining observable outputs must never block")

    monkeypatch.setattr(jax, "Array", PendingArray)
    driver = SimpleNamespace(_profile_completion_values=lambda: ())
    first, second = PendingArray(), PendingArray()
    log_data = {"observable": first}
    completion = _Completion(driver, lambda: log_data)
    completion.retain()
    log_data = {"observable": second}
    completion.retain()
    assert completion()[1] == (first, second)
    first.ready = True
    completion.retain()
    assert completion()[1] == (second,)
    second.ready = True
    log_data = {}
    completion.retain()
    assert completion()[1] == ()
