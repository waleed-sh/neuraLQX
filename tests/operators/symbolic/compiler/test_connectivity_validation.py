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
