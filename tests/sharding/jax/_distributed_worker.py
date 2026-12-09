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


"""Validate numerical ownership and collective transposes across separate interpreters."""

from tests.sharding.cluster import run_worker


def check():
    import jax
    from tests.sharding.jax.collectives import check_collective
    from tests.sharding.jax.collectives import check_connected_placement
    from tests.sharding.jax.collectives import check_rank_local_rows
    from tests.sharding.layouts import process_boundary_mesh

    check_rank_local_rows()
    check_connected_placement()
    if jax.local_device_count() > 1:
        with process_boundary_mesh() as mesh:
            check_collective(mesh, mesh.axis_names[0])


if __name__ == "__main__":
    run_worker(check)
