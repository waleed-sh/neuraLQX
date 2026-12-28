---
title: Conditions and comparisons
---

# Conditions and comparisons

Conditions specify the configurations and iterator visits on which a contribution exists. They can enforce truncation boundaries, select particular label sectors, or limit an all-pairs expression to a desired orientation. They must describe the operator's physical domain, rather than compensate for an unrelated invalid update after it has happened.

The language records conditions as [`PredicateExpr`](../../../api/public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.PredicateExpr) objects. A comparison builds a predicate tree. It does not inspect a sampled configuration at definition time.

## Restrict an entire term

[`where`](../../../api/public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.SymbolicDiscreteJaxOperator.where) adds a condition shared by all emissions in the current term. Repeated calls combine with logical AND. Their order in the fluent definition does not create separate groups of emissions. A later `where` also belongs to the same term, so put shared conditions before the emissions for clarity.

```python
import jax.numpy as jnp
import numpy as np
import neuralqx as nqx
from neuralqx.operator import symbolic as s

graph = nqx.graph.Graph(
    [((0, 0, 0), (1, 0, 0))], is_planar=True
)
hilbert = nqx.hilbert.U1Hilbert(graph, cutoff=2)
q = s.site("e").value

positive_sector = (
    s.SymbolicOperatorBuilder(hilbert, "positive_sector", hermitian=True)
    .for_each_site("e")
    .where(q > 0)
    .where(q <= 2)
    .emit(matrix_element=1)
    .compile()
)
np.testing.assert_allclose(
    np.diag(positive_sector.to_dense()), [0, 0, 0, 1, 1]
)
```

This is a projector onto positive charge for the one-coordinate example. On a larger space, an all-sites iterator would sum local projectors, giving the number of positive coordinates. The iterator is part of the mathematical definition.

## Compose logical expressions

Use `&` for conjunction, `|` for disjunction, and `~` for negation. Parenthesise comparisons before combining them, for example `(q > 0) & (q < 2)`. For a list of conditions, [`ExpressionContext`](../../../api/public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.ExpressionContext) provides `all_of`, `any_of`, and `not_`.

```python
ctx = s.ExpressionContext()
nonzero_condition = ctx.any_of(q < 0, q > 0)
nonzero = (
    s.SymbolicOperatorBuilder(hilbert, "nonzero_sector", hermitian=True)
    .for_each_site("e")
    .where(nonzero_condition)
    .emit(matrix_element=1)
    .compile()
)
np.testing.assert_allclose(np.diag(nonzero.to_dense()), [1, 1, 0, 1, 1])
```

Do not use Python `and`, `or`, `not`, or a Python `if` to choose between symbolic conditions. Those operations ask Python to make a decision while building the operator. Likewise, write `(0 < q) & (q < 2)` instead of a chained comparison. Use an explicit comparison rather than passing a numerical expression directly to `where`.

## Compare site values and indices {#compare-values-rather-than-expression-trees}

Two different sites can carry the same charge. For selectors `i` and `j`, the condition `i.index != j.index` excludes visits to the same coordinate. The condition `i.value == j.value` selects equal charges in the current configuration. The shorthand `i == j` also compares charges.

The [ordered pair iterator](iterators.md) visits both orientations of each pair and includes the diagonal. Combining the conditions counts ordered pairs of distinct sites carrying equal charges.

```python
pair_graph = nqx.graph.Graph(
    [((0, 0, 0), (1, 0, 0)), ((1, 0, 0), (2, 0, 0))],
    is_planar=True,
)
pair_space = nqx.hilbert.U1Hilbert(pair_graph, cutoff=1)
i, j = s.site("i"), s.site("j")
equal_charge = (
    s.SymbolicOperatorBuilder(pair_space, "equal_charge", hermitian=True)
    .for_each_pair("i", "j")
    .where((i.index != j.index) & (i.value == j.value))
    .emit(matrix_element=1)
    .compile()
)
sources = jnp.array([[1, 1], [1, -1]], dtype=pair_space.dtype)
_, values = equal_charge.get_conn_padded(sources)
np.testing.assert_allclose(values.sum(axis=-1), [2, 0])
```

For `[1, 1]`, both `(0, 1)` and `(1, 0)` contribute. For `[1, -1]`, neither contributes. The same comparison syntax works with arithmetic expressions, for example `i.value + 1 == j.value`.

In neuraLQX 2.0.0, `==` and `!=` between two amplitude expressions could silently produce a constant condition. For code that also runs on that release, use `ctx.ne(i.index, j.index) & ctx.eq(i.value, j.value)`. Rebuild affected operators and recheck results against a small basis.

To compare the structure of two expressions in Python, use [`left.same_as(right)`](../../../api/public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr.same_as). Keep symbolic comparisons inside the operator definition. Converting an equality predicate to a Python boolean compares the expression trees without reading any charges.

## Shared guards and branch guards

If a term should emit both an upward and a downward move with different boundary conditions, use independent `emit_if` calls or separate terms. A shared guard requiring both boundaries to be satisfied would remove both moves at either endpoint. [Emissions and matrix elements](emissions.md#independent-emissions) demonstrates this with ladder operators.

For mutually exclusive alternatives, use `emit_if`, `emit_elseif`, and `emit_else`. For a single emission whose update follows one of two paths, use [`Update.cond`](updates/chaining.md#choose-an-update-with-a-condition). These choices describe different branching structures even when a simple example happens to produce the same result.

## Numerical safety and admissibility

A guard can express that a denominator is nonzero or an occupation is below a cutoff. It does not make the compiler a general theorem prover. In particular, the current [`NQXDSL-E003`](messages.md#lint-code-nqxdsl-e003) check reports direct division by a runtime site value without proving that a surrounding guard excludes zero. The message reference gives a finite-basis construction that avoids this ambiguity.

Use source reads in conditions. Target reads belong to a matrix element after an update has completed. Finally, local bounds are only part of validity. A move can satisfy every scalar bound while violating a vertex Gauss constraint. The [admissibility guide](spaces.md) explains how to check the whole resulting configuration.
