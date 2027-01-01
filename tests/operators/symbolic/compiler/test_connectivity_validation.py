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


"""Protect diagnostic counts, ordering and examples at the branch limit."""

import numpy as np

from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.diagnostics.rules import DiagnosticRuleContext
from neuralqx.operator.symbolic.compiler.diagnostics.rules import (
    connectivity_rules as rules,
)
from tests.operators.symbolic.reference import fock_space


def _context(op, **options):
    return DiagnosticRuleContext(
        operator=op,
        ir=op.to_ir(),
        options=s.SymbolicCompilerOptions(**options),
    )


def _diagnose(ctx):
    return rules.GeneratedConnectivityValidityRule().run(ctx)


def _problem():
    hi = fock_space(1, N=2, n_particles=1)
    i = s.site("i").value
    return (
        s.SymbolicOperatorBuilder(hi, "guarded emissions")
        .for_each_site("i")
        .emit_if(i > 0, s.shift("i", 1), matrix_element=0.0)
        .emit(s.shift("i", 2), matrix_element=1.0)
        .for_each_site("i")
        .emit(s.shift("i", -3), matrix_element=-1.0)
        .build()
    )


def test_valid_emissions_spend_the_global_budget_even_at_zero_weight(monkeypatch):
    samples = np.array([[0, 1], [1, 0], [1, 0]], dtype=np.int32)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples)
    ctx = _context(_problem(), lint_branch_sample_cap=4)
    findings = {d.code: dict(d.context) for d in _diagnose(ctx)}
    assert set(findings) == {"NQXDSL-W301", "NQXDSL-W302", "NQXDSL-W303"}
    for details in findings.values():
        assert details["sampled_branch_count"] == 4
        examples = details["examples"]
        assert [e["emission_index"] for e in examples] == [1, 0, 1]
        assert [e["target_state"] for e in examples] == [(2, 1), (0, 2), (0, 3)]
        assert all(e["source_state"] == (0, 1) for e in examples)
    assert [e["illegal_positions"] for e in findings["NQXDSL-W303"]["examples"]] == [
        (0,),
        (1,),
        (1,),
    ]


def test_each_failing_source_is_reported_once(monkeypatch):
    samples = np.array([[0, 1], [1, 0], [0, 1], [1, 0]], dtype=np.int32)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples)
    original = rules.make_kbody_runner

    def selective(*args, **kwargs):
        run = original(*args, **kwargs)

        def evaluate(x):
            if int(x[0]):
                raise ValueError("unavailable on this row")
            return run(x)

        return evaluate

    monkeypatch.setattr(rules, "make_kbody_runner", selective)
    findings = _diagnose(_context(_problem(), lint_branch_sample_cap=5))
    failures = [dict(d.context) for d in findings if d.code == "NQXDSL-I302"]
    assert failures == [{"evaluation_failure_count": 1}]


def test_bounded_blocks_match_scalar_diagnostics_including_the_tail(monkeypatch):
    from neuralqx.operator.symbolic.compiler.diagnostics.rules import _sampled

    samples = np.array([[0, 1], [1, 0]] * 3 + [[0, 1]], dtype=np.int32)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples)
    ctx = _context(_problem(), lint_branch_sample_cap=32)
    monkeypatch.setattr(_sampled, "_MAX_BATCH_BYTES", 1)
    scalar = _diagnose(ctx)
    assert scalar
    monkeypatch.setattr(_sampled, "_MAX_BATCH_BYTES", 4096)
    monkeypatch.setattr(_sampled, "_MAX_SOURCES", 3)
    assert _diagnose(ctx) == scalar


def test_batching_does_not_dispatch_once_per_source(monkeypatch):
    from neuralqx.operator.symbolic.compiler.diagnostics.rules import _sampled

    calls = []

    def runner(x):
        calls.append(x.shape)
        return x[None, :], x[:1], x[:1] > 0

    samples = np.arange(30, dtype=np.int32).reshape(15, 2)
    monkeypatch.setattr(_sampled, "_MAX_BATCH_BYTES", 21 * 4)
    options = dict(branches=1, amplitude_dtype="float32", mapped=True)
    results = list(_sampled.sampled_rows(runner, samples, **options))
    assert [len(block[0]) for block in results] == [4, 4, 4, 3]
    assert len(calls) <= len(results)
    np.testing.assert_array_equal(
        np.concatenate([r[1][:, 0] for r in results]), samples
    )
    assert not list(_sampled.sampled_rows(runner, samples[:0], **options))


def test_block_membership_matches_scalar_domains_without_materialising_ranges():
    from types import SimpleNamespace
    from neuralqx.hilbert.local import ExplicitLocalSpace, LocalRange
    from neuralqx.operator.symbolic.compiler.diagnostics.rules import _sampled
    from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
        illegal_local_state_positions,
    )

    for spaces, rows in (
        (
            (
                LocalRange(5, -3, 4),
                ExplicitLocalSpace((-7, 2, 9)),
                LocalRange(-2, 3, 10000000),
            ),
            np.array([[5, -7, -2], [-4, 0, 1], [1, 9, 2], [-7, 2, 29999998]], np.int32),
        ),
        (
            (LocalRange(0.1, 0.1, 6, dtype=np.float32), ExplicitLocalSpace((0.1, 0.3))),
            np.array([[0.3, 0.3], [0.35, 0.2], [np.nan, 0.1], [np.inf, 0.1]]),
        ),
        ((LocalRange(-2, 2, 3),), np.array([[0], [2], [2**64 - 2]], np.uint64)),
        ((LocalRange(-2, 2, 3),), np.array([[0.0], [0.2], [2.0]])),
        ((ExplicitLocalSpace(tuple(range(30))),), np.array([[2], [29], [30]])),
        (None, np.array([[0.0, 0.25], [0.1, 0.3]])),
    ):
        hi = SimpleNamespace(local_spaces=spaces)
        basis = np.array([0.0, 0.3])
        actual = _sampled.invalid_sites(hi, basis, rows)
        for mask, row in zip(actual, rows, strict=True):
            assert tuple(np.flatnonzero(mask)) == illegal_local_state_positions(
                row, basis, hilbert=hi
            )


def test_constraint_batches_preserve_unknown_results_and_custom_row_order():
    from types import SimpleNamespace
    from neuralqx.hilbert.constraint.linear import LinearConstraint
    from neuralqx.operator.symbolic.compiler.diagnostics.rules import _sampled

    rows = np.array([[0, 1], [1, 1], [2, 0], [1, 1]], np.int32)
    linear = LinearConstraint.sum((0, 1), target=1)
    hi = SimpleNamespace(constraint=linear)
    np.testing.assert_array_equal(
        _sampled.constraint_failures(hi, rows), [False, True, True, True]
    )
    calls = []

    def custom(batch):
        calls.append(batch.tolist())
        if batch[0, 0] == 2:
            raise ValueError("unavailable")
        return linear(batch)

    hi.constraint = custom
    np.testing.assert_array_equal(
        _sampled.constraint_failures(hi, rows), [False, True, False, True]
    )
    assert calls == [[row.tolist()] for row in rows]


def test_conditional_and_global_programs_keep_scalar_control_flow(monkeypatch):
    x = s.site("i").value
    op = (
        s.SymbolicOperatorBuilder(fock_space(1, N=2), "control flow")
        .for_each_site("i")
        .emit(
            s.Update.cond(x > 0, if_true=s.shift("i", 1), if_false=s.write("i", 0)),
            matrix_element=1.0,
        )
        .globally()
        .emit(s.write(1, -1), matrix_element=1.0)
        .build()
    )
    samples = np.array([[0, 1], [1, 0], [0, 0]], np.int32)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples)
    original = rules.sampled_rows
    calls = []

    def recording(*args, **kwargs):
        calls.append(kwargs["mapped"])
        yield from original(*args, **kwargs)

    monkeypatch.setattr(rules, "sampled_rows", recording)
    findings = _diagnose(_context(op))
    assert calls == [False, False]
    assert sorted(
        dict(d.context)["sampled_branch_count"]
        for d in findings
        if d.code == "NQXDSL-W303"
    ) == [2, 3]


def test_empty_and_fully_masked_batches_do_not_consume_the_budget(monkeypatch):
    op = (
        s.SymbolicOperatorBuilder(fock_space(1, N=2), "inactive")
        .for_each_site("i")
        .emit_if(s.site("i").value < 0, s.shift("i", 9), matrix_element=1.0)
        .for_each_site("i")
        .emit(s.shift("i", 4), matrix_element=1.0)
        .build()
    )
    samples = np.array([[0, 1], [1, 0]], np.int32)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples)
    findings = _diagnose(_context(op, lint_branch_sample_cap=1))
    (invalid,) = (dict(d.context) for d in findings if d.code == "NQXDSL-W303")
    assert invalid["sampled_branch_count"] == 1
    assert invalid["examples"][0]["target_state"] == (4, 1)
    monkeypatch.setattr(rules, "sample_source_states", lambda *a, **k: samples[:0])
    assert [d.code for d in _diagnose(_context(op))] == ["NQXDSL-I303"]
