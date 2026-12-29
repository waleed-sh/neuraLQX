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


"""Structural comparisons of expressions with shared operands."""

import pytest

from neuralqx.operator.symbolic import AmplitudeExpr
from neuralqx.operator.symbolic import PredicateExpr


def test_repeated_squaring_visits_each_constant_pair_once_per_comparison():
    visits = []

    class CountedInt(int):
        def __ne__(self, other):
            visits.append(int(self))
            return super().__ne__(other)

        def __hash__(self):
            raise AssertionError("Structural comparison must not hash the expression tree")

    def build():
        expr = AmplitudeExpr.constant(CountedInt(0))
        for i in range(1, 15):
            expr = expr * expr + CountedInt(i)
        return expr

    left, right = build(), build()
    assert left.same_as(left)
    assert not visits
    # Expanding every path would compare these 15 constants 32,767 times.
    for _ in range(2):
        visits.clear()
        assert left.same_as(right)
        assert len(visits) == 15
        assert sorted(visits) == list(range(15))


@pytest.mark.parametrize("changed_operand", [0, 1])
def test_unequal_pairs_are_detected_with_different_sharing_patterns(changed_operand):
    def term(default=1):
        return (AmplitudeExpr.symbol("g", default=default) + AmplitudeExpr.static_index(0)).conj()

    part = term()
    shared = (part * part).sqrt()
    expanded = (term() * term()).sqrt()
    changed = [term(), term()]
    changed[changed_operand] = term(2)
    different = (changed[0] * changed[1]).sqrt()

    assert shared.same_as(expanded) and expanded.same_as(shared)
    assert not shared.same_as(different)
    assert not different.same_as(shared)
    assert isinstance(shared == expanded, PredicateExpr)
    assert isinstance(shared != different, PredicateExpr)
    assert bool(shared == expanded) and bool(shared != different)
    assert hash(shared) == hash(expanded)
    assert {shared: "cached"}[expanded] == "cached"
    assert len({shared, expanded, different}) == 2


def test_deep_expression_comparison_stays_iterative():
    def build(name):
        expr = AmplitudeExpr.symbol(name)
        for _ in range(2048):
            expr = -expr
        return expr

    left, same, other = build("x"), build("x"), build("y")
    assert left.same_as(same)
    assert not left.same_as(other)
