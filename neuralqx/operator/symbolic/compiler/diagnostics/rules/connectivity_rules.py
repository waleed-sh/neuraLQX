# Copyright (c) 2026 The neuraLQX and nkDSL Authors - All rights reserved.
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


"""Connectivity diagnostics rules based on lowered term-runner execution."""

from __future__ import annotations

from typing import Any

import numpy as np

from neuralqx.operator.symbolic.compiler.diagnostics.models import DSLDiagnostic
from neuralqx.operator.symbolic.compiler.diagnostics.rules._sampled import (
    constraint_failures,
    invalid_sites,
    sampled_rows,
)
from neuralqx.operator.symbolic.compiler.diagnostics.rules.base import (
    AbstractDiagnosticRule,
)
from neuralqx.operator.symbolic.compiler.diagnostics.rules.base import (
    DiagnosticRuleContext,
)
from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    build_hilbert_support_lookup,
)
from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    sample_source_states,
)
from neuralqx.operator.symbolic.compiler.diagnostics.state_sampling import (
    state_to_tuple,
)
from neuralqx.operator.symbolic.compiler.lowering.jax_lowerer import (
    infer_shift_mod_spec_from_hilbert,
)
from neuralqx.operator.symbolic.compiler.lowering.jax_lowerer import make_kbody_runner


def _example_payload(
    source_state: np.ndarray,
    target_state: np.ndarray,
    *,
    emission_index: int,
    illegal_positions: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Builds one structured example payload.

    Args:
        source_state: Source state vector.
        target_state: Connected/target state vector.
        emission_index: Emission index inside the term.
        illegal_positions: Optional illegal local-state site indices.

    Returns:
        Structured context payload.
    """
    payload: dict[str, Any] = {
        "source_state": tuple(np.asarray(source_state).tolist()),
        "target_state": tuple(np.asarray(target_state).tolist()),
        "emission_index": int(emission_index),
    }
    if illegal_positions is not None:
        payload["illegal_positions"] = illegal_positions
    return payload


def _record_failures(
    counts,
    examples,
    name,
    failed,
    sources,
    owners,
    slots,
    rows,
    emission_count,
    *,
    illegal=None,
):
    """Count all violations and materialize only the first three examples."""
    indices = np.flatnonzero(failed)
    if not len(indices):
        return
    counts[name] = counts.get(name, 0) + len(indices)
    bucket = examples.setdefault(name, [])
    for i in indices[: 3 - len(bucket)]:
        bucket.append(
            _example_payload(
                sources[owners[i]],
                rows[i],
                emission_index=int(slots[i] % emission_count),
                illegal_positions=(
                    tuple(map(int, np.flatnonzero(illegal[i])))
                    if illegal is not None
                    else None
                ),
            )
        )


class GeneratedConnectivityValidityRule(AbstractDiagnosticRule):
    """Reports invalid generated connected states from sampled runner execution.

    This rule intentionally reuses the JAX lowerer term-runner builder so
    diagnostics and lowering semantics remain in lockstep as DSL behavior
    evolves.
    """

    @property
    def name(self) -> str:
        return "generated_connectivity_validity"

    def run(self, context: DiagnosticRuleContext) -> tuple[DSLDiagnostic, ...]:
        operator = context.operator
        ir = context.ir
        options = context.options
        hilbert = operator.hilbert

        samples = sample_source_states(
            hilbert,
            max_samples=options.lint_state_sample_size,
        )
        if samples is None or samples.size == 0:
            return (
                DSLDiagnostic.create(
                    code="NQXDSL-I303",
                    severity="info",
                    message=(
                        "Skipped sampled connectivity checks because no source states "
                        "could be obtained through direct sampling or bounded indexing."
                    ),
                    operator_name=ir.operator_name,
                    suggestion=(
                        "Provide a constraint-aware hilbert.random_state implementation "
                        "to enable connectivity diagnostics without Hilbert enumeration."
                    ),
                    context={"lint_state_sample_size": options.lint_state_sample_size},
                ),
            )

        support_lookup = build_hilbert_support_lookup(
            hilbert,
            max_states=options.lint_max_exact_hilbert_states,
        )
        local_states = getattr(hilbert, "local_states", None)
        try:
            shift_mod_spec = infer_shift_mod_spec_from_hilbert(hilbert)
        except Exception:
            shift_mod_spec = None
        if shift_mod_spec is None:
            shift_mod_state_min = None
            shift_mod_mod_span = None
        else:
            shift_mod_state_min, shift_mod_mod_span = shift_mod_spec

        outside_support_counts: dict[str, int] = {}
        outside_support_examples: dict[str, list[dict[str, Any]]] = {}
        constraint_counts: dict[str, int] = {}
        constraint_examples: dict[str, list[dict[str, Any]]] = {}
        illegal_counts: dict[str, int] = {}
        illegal_examples: dict[str, list[dict[str, Any]]] = {}
        evaluation_failures: dict[str, int] = {}

        sampled_branches = 0
        max_branch_samples = max(1, int(options.lint_branch_sample_cap))

        for term in ir.terms:
            emission_count = max(1, len(term.effective_emissions))
            try:
                runner = make_kbody_runner(
                    term,
                    ir.hilbert_size,
                    np.dtype(ir.dtype_str),
                    shift_mod_state_min=shift_mod_state_min,
                    shift_mod_mod_span=shift_mod_mod_span,
                )
            except Exception:
                name = str(term.name)
                evaluation_failures[name] = evaluation_failures.get(name, 0) + 1
                continue

            for block in sampled_rows(
                runner,
                samples,
                branches=len(term.iterator.index_sets) * emission_count,
                amplitude_dtype=ir.dtype_str,
                # A source-dependent conditional can turn into an eager
                # select under vmap. Retain the scalar runner in that case.
                mapped=bool(term.iterator.labels)
                and not any(
                    op.kind == "cond_branch"
                    for emission in term.effective_emissions
                    for op in emission.update_program.ops
                ),
            ):
                if block is None:
                    name = str(term.name)
                    evaluation_failures[name] = evaluation_failures.get(name, 0) + 1
                    continue
                sources, targets, valid = block
                # Visit order is source, iterator position, then emission.
                # A valid zero-weight branch still consumes validation budget.
                live = np.flatnonzero(valid)[: max_branch_samples - sampled_branches]
                sampled_branches += len(live)
                owners, slots = np.divmod(live, valid.shape[-1])
                if not len(live):
                    continue
                rows = targets[owners, slots]
                name = str(term.name)
                details = (sources, owners, slots, rows, emission_count)
                illegal = invalid_sites(hilbert, local_states, rows)
                _record_failures(
                    illegal_counts,
                    illegal_examples,
                    name,
                    illegal.any(axis=1),
                    *details,
                    illegal=illegal,
                )
                _record_failures(
                    constraint_counts,
                    constraint_examples,
                    name,
                    constraint_failures(hilbert, rows),
                    *details,
                )
                if support_lookup is not None:
                    outside = np.fromiter(
                        (state_to_tuple(row) not in support_lookup for row in rows),
                        dtype=bool,
                        count=len(rows),
                    )
                    _record_failures(
                        outside_support_counts,
                        outside_support_examples,
                        name,
                        outside,
                        *details,
                    )

                if sampled_branches >= max_branch_samples:
                    break
            if sampled_branches >= max_branch_samples:
                break

        diagnostics: list[DSLDiagnostic] = []

        if support_lookup is None:
            diagnostics.append(
                DSLDiagnostic.create(
                    code="NQXDSL-I301",
                    severity="info",
                    message=(
                        "Skipped exact Hilbert-support membership checks because "
                        "bounded support enumeration is unavailable or exceeds the "
                        "configured Hilbert-state limit."
                    ),
                    operator_name=ir.operator_name,
                    context={
                        "lint_max_exact_hilbert_states": options.lint_max_exact_hilbert_states
                    },
                )
            )

        for term_name in sorted(evaluation_failures):
            diagnostics.append(
                DSLDiagnostic.create(
                    code="NQXDSL-I302",
                    severity="info",
                    message=(
                        f"Skipped {evaluation_failures[term_name]} sampled branch evaluation(s) "
                        "because term execution failed in diagnostics mode."
                    ),
                    operator_name=ir.operator_name,
                    term_name=term_name,
                    suggestion=(
                        "Resolve unresolved symbols or unsupported runtime values to enable "
                        "full connectivity diagnostics for this term."
                    ),
                    context={
                        "evaluation_failure_count": evaluation_failures[term_name]
                    },
                )
            )

        for term_name in sorted(illegal_counts):
            diagnostics.append(
                DSLDiagnostic.create(
                    code="NQXDSL-W303",
                    severity="warning",
                    message=(
                        f"Generated connected states contain illegal local basis values "
                        f"for {illegal_counts[term_name]} sampled branch(es)."
                    ),
                    operator_name=ir.operator_name,
                    term_name=term_name,
                    suggestion="Adjust updates so each site remains in the local domain at that site.",
                    context={
                        "sampled_branch_count": illegal_counts[term_name],
                        "examples": tuple(illegal_examples.get(term_name, ())),
                    },
                )
            )

        for term_name in sorted(constraint_counts):
            diagnostics.append(
                DSLDiagnostic.create(
                    code="NQXDSL-W302",
                    severity="warning",
                    message=(
                        f"Generated connected states violate Hilbert constraints "
                        f"for {constraint_counts[term_name]} sampled branch(es)."
                    ),
                    operator_name=ir.operator_name,
                    term_name=term_name,
                    suggestion=(
                        "Restrict predicates/updates so generated states satisfy "
                        "hilbert.constraint(state)."
                    ),
                    context={
                        "sampled_branch_count": constraint_counts[term_name],
                        "examples": tuple(constraint_examples.get(term_name, ())),
                    },
                )
            )

        for term_name in sorted(outside_support_counts):
            diagnostics.append(
                DSLDiagnostic.create(
                    code="NQXDSL-W301",
                    severity="warning",
                    message=(
                        f"Generated connected states fall outside the Hilbert state space "
                        f"for {outside_support_counts[term_name]} sampled branch(es)."
                    ),
                    operator_name=ir.operator_name,
                    term_name=term_name,
                    suggestion="Ensure emitted states remain valid Hilbert configurations.",
                    context={
                        "sampled_branch_count": outside_support_counts[term_name],
                        "examples": tuple(outside_support_examples.get(term_name, ())),
                    },
                )
            )

        return tuple(diagnostics)


__all__ = ["GeneratedConnectivityValidityRule"]
