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


def test_joint_support_respects_guards_aliases_and_domain_budgets():
    from neuralqx.operator.symbolic.compiler.core.local_transforms import (
        _DomainAnalysis,
    )
    from neuralqx.operator.symbolic.compiler.core.actions import _constant

    analysis = _DomainAnalysis((-1, 1), 16, np.dtype("int32"))

    def swap(i, j):
        return analysis.analyze(
            i, ("read", j), ("predicate:ne", ("read", i), ("read", j))
        )

    first = swap(1, 7)
    assert first.xor_mask == -2
    remaining = analysis.remaining
    assert swap(3, 5) is first
    assert analysis.remaining == remaining
    assert swap(3, 3) is None
    assert swap(3, -1) is None
    assert swap(3, 16) is None
    assert analysis.analyze(1, ("read", 7), _constant(True)) is None
    many = (
        "predicate:and",
        *(("predicate:gt", ("read", i), _constant(0)) for i in range(10)),
    )
    assert analysis.analyze(0, _constant(7), many) is None
    analysis.remaining = 0
    assert analysis.analyze(0, _constant(7), _constant(True)) is None
    assert swap(4, 9) is first


def test_finite_maps_require_exact_active_arithmetic():
    from neuralqx.operator.symbolic.compiler.core.local_transforms import (
        _DomainAnalysis,
    )
    from neuralqx.operator.symbolic.compiler.core.actions import _constant

    analysis = _DomainAnalysis((0, 1), 2, np.dtype("int8"))
    x = ("read", 0)
    active = _constant(True)
    overflow = ("cast", ("add", x, _constant(127)))
    assert analysis.analyze(0, ("sub", overflow, _constant(127)), active) is None
    assert analysis.analyze(0, x, ("predicate:lt", overflow, _constant(0))) is None
    assert analysis.analyze(0, ("convert", "float32", x), active) is None
    assert analysis.analyze(0, ("mul", x, _constant(1.0)), active) is None
    huge = x
    for _ in range(20):
        huge = ("add", huge, huge)
    assert analysis.analyze(0, huge, active) is None
