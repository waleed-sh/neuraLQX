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


"""Traceable matrix elements distinguish source occupations from emitted ones."""

import operator

import numpy as np
import pytest

from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.ir.expressions import parse_symbol_declaration_args
from neuralqx.operator.symbolic.ir.term import KBodyIteratorSpec

from ..reference import fock_space
from ..reference import homogeneous_space
from ..reference import pauli_x
from ..reference import spin_space
from ..reference import static_range


@pytest.mark.parametrize("optimized", [True, False])
@pytest.mark.parametrize("delta", [-5, -1, 1, 7])
def test_modular_amplitude_matches_the_wrapped_row_and_unwrapped_source(
    optimized, delta
):
    h = homogeneous_space(static_range(start=-1, step=1, length=4))
    builder = s.SymbolicOperatorBuilder(h, "periodic clock")
    # Use the callable API so context reads are bound independently at each emission.
    builder.globally().emit(
        s.shift_mod(0, delta).to_program(),
        matrix_element=lambda ctx: (
            (ctx.source_index(0) + delta).wrap_mod()
            + 1j * (ctx.target_index(0) - ctx.source_index(0))
        ),
    )
    action = builder.compile(optimize_kernels=optimized)
    expected = np.zeros((4, 4), complex)
    for i, source in enumerate(range(-1, 3)):
        target = (source + delta + 1) % 4 - 1
        expected[i, target + 1] = target + 1j * (target - source)
    np.testing.assert_array_equal(action.to_dense(), expected)
    np.testing.assert_array_equal(action.adjoint.to_dense(), expected.conj().T)


@pytest.mark.parametrize(
    "op,compare",
    [
        (s.PredicateExpr.eq, operator.eq),
        (s.PredicateExpr.ne, operator.ne),
        (s.PredicateExpr.lt, operator.lt),
        (s.PredicateExpr.le, operator.le),
        (s.PredicateExpr.gt, operator.gt),
        (s.PredicateExpr.ge, operator.ge),
    ],
)
@pytest.mark.parametrize("optimized", [True, False])
def test_two_site_comparison_is_a_spectral_projector(op, compare, optimized):
    h = fock_space(2, N=2)
    a, b = s.source_index(0), s.source_index(1)
    measured = (
        s.SymbolicOperatorBuilder(h, "occupation projector", hermitian=True)
        .globally()
        .where(op(a, b))
        .emit(matrix_element=1)
        .compile(optimize_kernels=optimized)
    )
    states = np.asarray(h.all_states())
    reference = np.diag(compare(states[:, 0], states[:, 1]).astype(int))
    np.testing.assert_array_equal(measured.to_dense(), reference)
    np.testing.assert_array_equal((measured @ measured).to_dense(), reference)


@pytest.mark.parametrize(
    "declaration,error",
    [
        (("g", ("broken",)), TypeError),
        (("g", (("default", 2, 3),)), TypeError),
        (("g", ((" ", 2),)), ValueError),
        (("g", (("unexpected", 2),)), ValueError),
    ],
)
def test_malformed_symbol_declarations_raise_before_lowering(declaration, error):
    with pytest.raises(error):
        parse_symbol_declaration_args(declaration)


@pytest.mark.parametrize(
    "kind,value,display",
    [
        ("constant", 1 + 0j, "1"),
        ("constant", 2 + 3j, "(2+3j)"),
        ("symbol", "site:i:index", "i"),
        ("symbol", "site:i:occupation", "x[i].occupation"),
        ("symbol", "emit:j:value", "x'[j]"),
        ("symbol", "emit:j:index", "j"),
        ("symbol", "emit:j:occupation", "x'[j].occupation"),
        ("symbol", "tag:i:kind", "%tag:i:kind"),
    ],
)
def test_ir_distinguishes_source_target_and_free_symbols_in_printed_rules(
    kind, value, display
):
    expr = getattr(s.AmplitudeExpr, kind)(value)
    assert str(expr) == display
    assert str(expr.conj()) == f"conj({display})"


def test_iterator_dump_states_arity_and_how_many_rows_were_elided():
    assert KBodyIteratorSpec((), ((),)).format_iterate_line() == "globally"
    iterator = KBodyIteratorSpec(("i", "j"), ((0, 1), (1, 2), (2, 3), (3, 4)))
    shown = iterator.format_iterate_line(max_shown=2)
    assert "(i, j)" in shown and "(0, 1)" in shown and "(1, 2)" in shown
    assert "+2 more" in shown and "(2, 3)" not in shown


def test_logical_empty_all_and_any_are_their_identity_projectors():
    h = fock_space(1)
    for pred, value in [(s.PredicateExpr.and_(), 1), (s.PredicateExpr.or_(), 0)]:
        proj = (
            s.SymbolicOperatorBuilder(h, "logical identity")
            .globally()
            .where(pred)
            .emit(matrix_element=1)
        )
        np.testing.assert_array_equal(proj.compile().to_dense(), value * np.eye(2))
    with pytest.raises(ValueError):
        s.PredicateExpr("bad", ())
    with pytest.raises(TypeError):
        s.coerce_amplitude_expr(np.bool_(True))


def test_native_and_symbolic_subtraction_preserves_sign_on_both_operands():
    h = spin_space(0.5, 1)
    z = (
        s.SymbolicOperatorBuilder(h, "z")
        .globally()
        .emit(matrix_element=s.source_index(0))
        .build()
    )
    x = pauli_x(h, 0)
    expected_z = np.diag([-1, 1])
    expected_x = np.array([[0, 1], [1, 0]])
    for obj, expected in [
        (z - x, expected_z - expected_x),
        (x - z, expected_x - expected_z),
        (0 - z, -expected_z),
    ]:
        actual = obj.compile() if isinstance(obj, s.AbstractSymbolicOperator) else obj
        np.testing.assert_array_equal(actual.to_dense(), expected)
    assert z.__sub__(object()) is NotImplemented
    assert z.__rsub__(object()) is NotImplemented
