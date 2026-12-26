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


"""Small four-valent spin network for Hamiltonian and volume identities."""

import pytest

from neuralqx.graph import K5Graph
from neuralqx.hilbert.su2 import SU2Hilbert


@pytest.fixture(scope="module")
def k5():
    graph = K5Graph()
    return SU2Hilbert(graph, two_j_max=1, exact=True)
