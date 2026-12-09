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


"""Apply physical constraints and differentiate through a partitioned model on two ranks."""

from tests.sharding.cluster import run_worker


def check():
    import jax
    from tests.sharding.layouts import process_boundary_mesh

    from .observables import check_observable

    if jax.local_device_count() == 1:
        state, _, _ = check_observable("su2", (True, True, False), False)
        assert not state.samples.is_fully_addressable
        check_observable("wcl", (False, False, True), True)
    else:
        with process_boundary_mesh():
            from .geometry import check_geometry

            check_geometry(
                "spherical" if jax.local_device_count() == 3 else "spatial",
                (True, True, True),
            )
            for kind in ("qr", "su2", "wcl"):
                state, _, _ = check_observable(kind, (True, True, True), True)
                assert not state.samples.is_fully_addressable


if __name__ == "__main__":
    run_worker(check)
