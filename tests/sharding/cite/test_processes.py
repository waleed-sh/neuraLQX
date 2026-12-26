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


"""Check citation determinism in a distributed simulation with independent hash seeds."""

import pytest

from tests.sharding.cluster import run_cpu_cluster


@pytest.mark.distributed
def test_ranks_render_the_same_complete_bibliography(tmp_path):
    run_cpu_cluster("tests.sharding.cite.consistency", tmp_path)
