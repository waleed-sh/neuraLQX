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


"""A real monitor stops a replicated driver at the same measured step on every rank."""

from tests.sharding.cluster import run_worker


def check():
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.multihost_utils import process_allgather

    import jax
    from neuralqx import callbacks as cb
    from neuralqx.driver import AbstractVariationalDriver
    from tests.callbacks.test_monitor import request
    from tests.sharding.lqx.observables import check_observable
    from tests.sharding.nn.expectations import mode_context

    parts = jax.local_device_count()
    mode = (True, True, parts > 1)
    with mode_context(mode):
        state, op, expected = check_observable("wcl", mode, False)
        grid = state.samples

        class MeasuredDriver(AbstractVariationalDriver):
            def reset_step(self):
                super().reset_step()
                self.state.set_samples(
                    grid, log_density=jnp.zeros_like(grid[..., 0], dtype=jnp.float32)
                )

            def compute_loss_and_update(self):
                return self.state.expect(op), None

            def update_parameters(self, update):
                pass

        driver = MeasuredDriver(state, loss_name="curvature")
        live = cb.LiveMonitoringCallback(port=0, every=2)
        bar = cb.ProgressBar(8)
        seen = []

        class Observer(cb.Callback):
            priority = 20000

            def run_started(self, c):
                assert bool(live.monitor) == (jax.process_index() == 0)
                assert bool(bar._bar.disable) == (jax.process_index() != 0)

            def step_finished(self, c):
                seen.append(c.step)
                np.testing.assert_allclose(c.loss.mean, expected, atol=6e-6)
                if c.step == 1 and jax.process_index() == 0:
                    m = live.monitor
                    request(
                        m,
                        "/api/stop",
                        post=True,
                        headers={"X-Monitor-Token": m.snapshot()["token"]},
                    )

        try:
            driver.run(8, callbacks=(live, bar, Observer()))
            assert seen == [0, 1] and driver.step_count == 2
            np.testing.assert_array_equal(
                process_allgather(np.asarray(driver.step_count)), [2, 2]
            )
            if jax.process_index() == 0:
                live.monitor.finish(wait=True)
                snap = live.monitor.snapshot()
                assert snap["status"] == "stopped"
                assert [r["step"] for r in snap["rows"]] == seen
                for row in snap["rows"]:
                    np.testing.assert_allclose(
                        row["metrics"]["__objective__"][0], expected, atol=6e-6
                    )
            assert bar._bar is None
        finally:
            live.shutdown()


if __name__ == "__main__":
    run_worker(check)
