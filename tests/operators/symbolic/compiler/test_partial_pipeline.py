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


"""Check the executable contract when optional compiler passes are omitted."""

from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np
import pytest

from neuralqx.operator import symbolic as s
from neuralqx.operator.symbolic.compiler.core.actions import _UNKNOWN
from neuralqx.operator.symbolic.compiler.core.actions import _constant
from neuralqx.operator.symbolic.compiler.core.actions import _evaluate
from neuralqx.operator.symbolic.compiler.core.actions import _expression
from neuralqx.operator.symbolic.compiler.core.actions import _freeze_payload
from neuralqx.operator.symbolic.compiler.core.actions import _static_index
from neuralqx.operator.symbolic.compiler.core.context import SymbolicCompilationContext
from neuralqx.operator.symbolic.compiler.lowering.jax_lowerer import JAXSymbolicLowerer
from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import _evaluate_node
from neuralqx.operator.symbolic.compiler.lowering.kernel_lowerer import (
    make_kernel_function,
)
from neuralqx.operator.symbolic.compiler.passes.kernel_planning import (
    SymbolicKernelPlanningPass,
)

from ..reference import fock_space
from ..reference import homogeneous_space


def context(*, dedup=False, symbolic=None):
    if symbolic is None:
        h = fock_space(2)
        symbolic = (
            s.SymbolicOperatorBuilder(h, "two diagonal terms")
            .globally()
            .emit(matrix_element=2)
            .emit(matrix_element=-0.5)
            .build()
        )
    return SymbolicCompilationContext(
        operator=symbolic,
        ir=symbolic.to_ir(),
        options=s.SymbolicCompilerOptions(deduplicate_connected_components=dedup),
    )


@pytest.mark.parametrize("dedup", [True, False])
def test_lowerer_reconstructs_missing_analyses_and_preserves_every_matrix_element(
    dedup,
):
    ctx = context(dedup=dedup)
    artifact = JAXSymbolicLowerer().lower(ctx)
    np.testing.assert_array_equal(
        artifact.compiled_operator.to_dense(), 1.5 * np.eye(3)
    )
    assert artifact.compiled_operator.max_conn_size == (1 if dedup else 2)


def test_optimizer_without_collision_analysis_defers_to_the_exact_lowerer():
    ctx = context(dedup=True)
    metadata = SymbolicKernelPlanningPass().run(ctx)
    assert metadata["enabled"] is False
    assert "connectivity" in metadata["fallback_reason"]
    np.testing.assert_array_equal(
        JAXSymbolicLowerer().lower(ctx).compiled_operator.to_dense(), 1.5 * np.eye(3)
    )


@pytest.mark.parametrize("capacity", [1, 2, 4])
def test_raw_kernel_capacity_and_batch_layout_do_not_reorder_the_terms(capacity):
    ctx = context()
    SymbolicKernelPlanningPass().run(ctx)
    execute = make_kernel_function(ctx.analysis("kernel_plan"), 1, np.float32, capacity)
    for x in (jnp.array([2]), jnp.array([[[0], [2]], [[1], [0]]])):
        out, weight = execute(x)
        expected = ([2.0, -0.5] + [0] * capacity)[:capacity]
        np.testing.assert_array_equal(
            weight, np.broadcast_to(expected, (*x.shape[:-1], capacity))
        )
        assert out.shape == (*x.shape[:-1], capacity, 1)
    for malformed in (jnp.array(1), jnp.zeros((2, 2))):
        with pytest.raises(ValueError, match="final axis"):
            execute(malformed)


def test_fractional_occupation_domains_do_not_acquire_an_integer_wrap():
    h = homogeneous_space([-0.5, 0.5])
    op = (
        s.SymbolicOperatorBuilder(h, "fractional n")
        .globally()
        .emit(matrix_element=s.source_index(0))
        .build()
    )
    ctx = context(symbolic=op)
    SymbolicKernelPlanningPass().run(ctx)
    assert ctx.analysis("kernel_plan").wrap_spec is None
    np.testing.assert_array_equal(
        JAXSymbolicLowerer().lower(ctx).compiled_operator.to_dense(),
        np.diag([-0.5, 0.5]),
    )


@pytest.mark.parametrize(
    "node,expected",
    [
        (("read", 1), 4),
        (("convert", "float32", ("read", 0)), 2.0),
        (
            (
                "array",
                np.dtype(np.int16).str,
                (2,),
                np.array([7, -2], np.int16).tobytes(),
            ),
            [7, -2],
        ),
        (("target_read", 0, 1), 12),
        (("target_read", 8, 1), 4),
    ],
)
def test_lowered_scalar_dag_preserves_inputs_and_completed_target_labels(
    node, expected
):
    value = _evaluate_node(
        node,
        jnp.array([2, 4]),
        (),
        jnp.array([[11, 12]]),
        {0: 0},
        SimpleNamespace(wrap_spec=None),
        {},
    )
    np.testing.assert_array_equal(value, expected)


@pytest.mark.parametrize(
    "node,error,match",
    [
        (("symbol", "unknown"), KeyError, "unknown"),
        (("wrap_mod", ("read", 0)), ValueError, "modular"),
        (("unknown_node",), ValueError, "Unsupported"),
    ],
)
def test_invalid_scalar_lowerings_fail_with_the_offending_symbol_or_operation(
    node, error, match
):
    with pytest.raises(error, match=match):
        _evaluate_node(
            node, jnp.array([1]), (), None, {}, SimpleNamespace(wrap_spec=None), {}
        )


def test_array_constants_cannot_alias_different_dtypes_shapes_or_values_in_compiler_keys():
    data = np.array([2, 3], np.int16)
    key = _freeze_payload({"data": data, "site": s.site("i").index}, {"i": 1})
    duplicate = _freeze_payload(
        {"site": s.site("i").index, "data": data.copy()}, {"i": 1}
    )
    assert key == duplicate
    for other in (data.astype(np.float32), data[None], data[::-1]):
        assert key != _freeze_payload(
            {"data": other, "site": s.site("i").index}, {"i": 1}
        )
    assert _expression(2, {}) == _constant(2)


@pytest.mark.parametrize(
    "expr,match",
    [
        (s.AmplitudeExpr.constant(3), "out-of-range"),
        (s.AmplitudeExpr.constant(-4), "out-of-range"),
        (s.AmplitudeExpr.constant(2**33), "dtype"),
        (s.source_index(0), "state-dependent"),
    ],
)
def test_static_coordinates_require_an_exact_provable_legal_site(expr, match):
    with pytest.raises(ValueError, match=match):
        _static_index(expr, {}, 3)
    assert _static_index(s.AmplitudeExpr.constant(-1), {}, 3) == 2


@pytest.mark.parametrize(
    "node",
    [
        ("select", ("read", 1), _constant(1), _constant(0)),
        _constant(np.inf),
        _constant(1j),
    ],
)
def test_integer_proofs_decline_unknown_predicates_and_non_integer_coefficients(node):
    assert _evaluate(node, {}, [0, 0, 2**31 - 1]) is _UNKNOWN


@pytest.mark.parametrize(
    "option",
    [
        "lint_state_sample_size",
        "lint_branch_sample_cap",
        "lint_max_exact_hilbert_states",
    ],
)
def test_scientific_validation_sample_budgets_are_positive(option):
    with pytest.raises(ValueError):
        s.SymbolicCompilerOptions(**{option: 0})
