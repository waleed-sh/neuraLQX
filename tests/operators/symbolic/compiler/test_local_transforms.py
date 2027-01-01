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


def _plan(builder, *, deduplicate=True):
    from neuralqx.operator import symbolic as s
    from neuralqx.operator.symbolic.compiler.core.context import (
        SymbolicCompilationContext,
    )
    from neuralqx.operator.symbolic.compiler.passes.deduplication import (
        SymbolicDeduplicationPass,
    )
    from neuralqx.operator.symbolic.compiler.passes.kernel_planning import (
        SymbolicKernelPlanningPass,
    )

    op = builder.build()
    ctx = SymbolicCompilationContext(
        operator=op,
        ir=op.to_ir(),
        options=s.SymbolicCompilerOptions(deduplicate_connected_components=deduplicate),
    )
    SymbolicDeduplicationPass().run(ctx)
    SymbolicKernelPlanningPass().run(ctx)
    return ctx.require_analysis("kernel_plan")


@pytest.mark.parametrize("basis", [(-1, 1), (2, 7), (0, 1), (-7, 13)])
@pytest.mark.parametrize("dedup", [False, True])
def test_guarded_exchange_is_proved_on_arbitrary_binary_bases(basis, dedup):
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import homogeneous_space

    hi = homogeneous_space(basis, N=3)
    i, j = s.site("i"), s.site("j")
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "unrelated")
        .for_each(("i", "j"), over=((0, 1), (2, 1), (1, 1)))
        .where(i != j)
        .emit(s.swap("i", "j"), matrix_element=1.0),
        deduplicate=dedup,
    )
    facts = plan.coordinate_transformations(np.int32, hilbert_size=3)
    assert set(facts) == {(0, 0), (0, 1), (1, 2), (1, 1)}
    for fact in facts.values():
        assert fact.xor_mask == basis[0] ^ basis[1]
        assert dict(fact.pairs) == dict(zip(basis, basis[::-1], strict=True))
    assert not plan.coordinate_transformations(np.float32, hilbert_size=3)
    assert not plan.coordinate_transformations(np.int32, hilbert_size=3, weak_type=True)


def test_every_guard_in_an_equivalence_class_contributes_to_liveness():
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import fock_space

    hi = fock_space(1, N=2)
    i, j = s.site("i"), s.site("j")
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "two guards")
        .for_each(("i", "j"), over=((0, 1),))
        .emit_if(i != j, s.swap("i", "j"), matrix_element=2.0)
        .emit_if(i == j, s.swap("i", "j"), matrix_element=1.0)
    )
    assert plan.connectivity.groups == ((0, 1),)
    assert not plan.coordinate_transformations(np.int32, hilbert_size=2)


def test_ordered_aliases_conditionals_and_modular_shifts():
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import fock_space

    hi = fock_space(2, N=2)
    x = s.source_index(0)
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "ordered")
        .globally()
        .emit(s.shift(0, 1).shift(0, -1), matrix_element=1.0)
        .emit(s.shift(0, 2).write(0, 1), matrix_element=1.0)
        .emit(s.shift_mod(0, 1), matrix_element=1.0)
        .emit(
            s.Update.cond(x > 0, if_true=s.shift(0, -1), if_false=s.write(0, 2)),
            matrix_element=1.0,
        )
        .emit(s.write(x, 1), matrix_element=1.0),
        deduplicate=False,
    )
    facts = plan.coordinate_transformations(np.int32, hilbert_size=2)
    assert facts[0, 0].identity
    assert facts[1, 0].constant == 1
    assert facts[2, 0].pairs == ((0, 1), (1, 2), (2, 0))
    assert facts[3, 0].pairs == ((0, 2), (1, 0), (2, 1))
    assert len(facts) == 4


def test_guarded_shift_uses_only_live_labels_and_never_uses_an_inexact_guard():
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import fock_space

    hi = fock_space(2, N=2)
    x = s.source_index(0)
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "shifts")
        .globally()
        .emit_if(x < 2, s.shift(0, 1), matrix_element=1.0)
        .emit_if(x + 127 < 129, s.shift(0, 1), matrix_element=1.0)
        .emit_if(x < 0, s.shift(0, 1), matrix_element=1.0),
        deduplicate=False,
    )
    narrow = plan.coordinate_transformations(np.int8, hilbert_size=2)
    assert list(narrow) == [(0, 0)]
    assert narrow[0, 0].displacement == 1
    assert narrow[0, 0].pairs == ((0, 1), (1, 2))
    wide = plan.coordinate_transformations(np.int32, hilbert_size=2)
    assert wide[1, 0] == narrow[0, 0]


def test_guarded_cycles_match_reference_lowering_on_the_complete_basis():
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import homogeneous_space

    hi = homogeneous_space((2, 7), N=3)
    i, j, k = s.site("i"), s.site("j"), s.site("k")
    builder = (
        s.SymbolicOperatorBuilder(hi, "cycles")
        .for_each(("i", "j", "k"), over=((0, 1, 2), (1, 2, 0), (0, 1, 0), (1, 1, 2)))
        .where(i != j)
        .emit_if(j != k, s.permute("i", "j", "k"), matrix_element=1.0)
    )
    plan = _plan(builder, deduplicate=False)
    facts = plan.coordinate_transformations(np.int32, hilbert_size=3)
    reference = builder.compile(
        optimize_kernels=False, deduplicate_connected_components=False
    )
    states = np.asarray(hi.all_states(), dtype=np.int32)
    targets, weights = map(np.asarray, reference.get_conn_padded(states))
    assert any(fact.identity for fact in facts.values())
    assert any(fact.xor_mask == 5 for fact in facts.values())
    for slot, action in enumerate(plan.actions):
        active = weights[:, slot] != 0
        for site, _ in action.target.coordinates:
            if not active.any():
                assert (slot, site) not in facts
                continue
            relation = facts[slot, site]
            actual = set(
                zip(states[active, site], targets[active, slot, site], strict=True)
            )
            assert set(relation.pairs) == actual


def test_analysis_declines_unavailable_or_oversized_domains_and_preserves_plan():
    from dataclasses import replace
    from neuralqx.operator import symbolic as s
    from tests.operators.symbolic.reference import fock_space

    hi = fock_space(1, N=2)
    plan = _plan(
        s.SymbolicOperatorBuilder(hi, "domains")
        .globally()
        .emit(s.write(0, 0), matrix_element=1.0)
    )
    before = plan.as_dict()
    assert plan.coordinate_transformations(np.uint8, hilbert_size=2)[0, 0].constant == 0
    for basis in ((), (-1, 1), (0, 256), (0.0, 1.0), tuple(range(65))):
        assert not replace(plan, local_states=basis).coordinate_transformations(
            np.uint8, hilbert_size=2
        )
    assert not replace(plan, fallback_reason="unsupported").coordinate_transformations(
        np.int32, hilbert_size=2
    )
    assert plan.as_dict() == before
