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


"""Run physical driver updates on global arrays owned by two separate processes."""

from tests.sharding.cluster import run_worker


def check():
    import jax
    from tests.driver.reference import check_heterogeneous_step
    from tests.driver.reference import check_joint_steps
    from tests.sharding.driver.sampling import check_live_step
    from tests.sharding.layouts import execution
    from tests.sharding.layouts import process_boundary_mesh

    n = jax.device_count()
    if jax.local_device_count() in (3, 4):
        with process_boundary_mesh():
            check_joint_steps(width=2, chains=n)
            check_live_step(2)
            check_heterogeneous_step(width=2, chains=n)
    else:
        for sample, operator, width in (
            (True, False, 1),
            (False, True, 1),
            (False, False, n),
        ):
            with execution(samples=sample, operators=operator, tensor=width):
                check_joint_steps((0, 1), width=width, chains=n)


if __name__ == "__main__":
    run_worker(check)
