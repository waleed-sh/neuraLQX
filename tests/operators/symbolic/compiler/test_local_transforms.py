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

"""Independent finite-state checks for active coordinate proofs."""

import numpy as np
import pytest

from neuralqx.operator.symbolic.compiler.core.local_transforms import _classify


@pytest.mark.parametrize(
    "relation, identity, constant, delta, mask",
    [
        ({-1: -1, 1: 1}, True, None, 0, 0),
        ({1: 0, 2: 0}, False, 0, None, None),
        ({0: 1, 1: 2, 2: 3}, False, None, 1, None),
        ({7: 2, 2: 7}, False, None, None, 5),
        ({-1: 1, 1: -1}, False, None, None, -2),
        ({0: 1, 1: 2, 2: 0}, False, None, None, None),
        ({-128: 127}, False, 127, None, -1),
    ],
)
def test_exact_unary_alternatives(relation, identity, constant, delta, mask):
    fact = _classify(relation, np.dtype("int8"))
    assert fact.pairs == tuple(sorted(relation.items()))
    assert fact.identity is identity
    assert (fact.constant, fact.displacement, fact.xor_mask) == (constant, delta, mask)
    assert _classify({}, np.dtype("int8")) is None
