---
title: Changelog
---

# Change Log {#change-log}

!!! note "Changelog for v1.X"

    For earlier releases, see the [v1.X changelog archived with v1.1.3](https://neuralqx.readthedocs.io/en/v1.1.3/change_log.html).

## neuraLQX v2.0.1 (Unreleased) {#neuralqx-v2-0-1}

### Breaking changes {#v2-0-1-breaking-changes}

- Comparing two [`AmplitudeExpr`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr) objects with `==` or `!=` now returns a [`PredicateExpr`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.PredicateExpr). Python truth tests on ordering comparisons and compound predicates now raise `TypeError`. Use `&`, `|` and `~` to [combine symbolic conditions](../concepts/operators/symbolic/conditions.md#compose-logical-expressions). ([PR #10](https://github.com/waleed-sh/neuraLQX/pull/10))

### New features {#v2-0-1-new-features}

- [`AmplitudeExpr.same_as`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr.same_as) compares the structure of two expressions and returns a Python `bool`. Use `left.same_as(right)` in place of `(left == right) is True`. Dictionary keys and sets still use structural equality. ([PR #10](https://github.com/waleed-sh/neuraLQX/pull/10))

### Changes {#v2-0-1-changes}

- The [GPU installation guide](../distributed/single-gpu.md#using-an-existing-gpu-runtime) now explains how to reuse a working JAX GPU backend in Google Colab and avoid installing a second CUDA plugin. ([PR #8](https://github.com/waleed-sh/neuraLQX/pull/8))

### Bug fixes {#v2-0-1-bug-fixes}

- [`CallableDiscreteConstraint`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.CallableDiscreteConstraint) now distinguishes predicates by callable identity unless you supply a `hash_key`. Previously, switching predicates could silently reuse the first constraint and sample the wrong sector. ([Issue #4](https://github.com/waleed-sh/neuraLQX/issues/4), [PR #6](https://github.com/waleed-sh/neuraLQX/pull/6))
- Generic rejection sampling in [`random_state`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.random_state) now works under `jax.jit` and when [Metropolis chains](../concepts/samplers/metropolis.md) are initialised or redrawn. Sampling still reports failure if any partition exhausts its trial budget. ([Issue #5](https://github.com/waleed-sh/neuraLQX/issues/5), [PR #6](https://github.com/waleed-sh/neuraLQX/pull/6))
- Variational Monte Carlo now selects the correct estimator for [compiled symbolic operators](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.CompiledOperator) with Plum 2.9.0 and beartype 0.23.1. Previously, [`expect_and_grad`](public/neuralqx/vqs/index.md#neuralqx.vqs.expect_and_grad) could raise `NeuralqxNotImplementedError` on the first step. ([Issue #7](https://github.com/waleed-sh/neuraLQX/issues/7), [PR #8](https://github.com/waleed-sh/neuraLQX/pull/8))
- [Symbolic comparisons](../concepts/operators/symbolic/conditions.md#compare-values-rather-than-expression-trees) now preserve both operands. For example, `i.value != j.value` compares the stored labels and `i.index != j.index` compares the site indices. Previously, Python could turn either condition into a constant before compilation, silently changing the operator. ([Issue #9](https://github.com/waleed-sh/neuraLQX/issues/9), [PR #10](https://github.com/waleed-sh/neuraLQX/pull/10))
- [`CallableDiscreteConstraint`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.CallableDiscreteConstraint) now requires a mask of shape `states.shape[:-1]`, with one decision per state. Previously, a predicate that returned a scalar for a batch could accept or reject every state at once. ([Issue #11](https://github.com/waleed-sh/neuraLQX/issues/11), [PR #17](https://github.com/waleed-sh/neuraLQX/pull/17))
- Hilbert space construction now validates every part of a [constraint composed with `&`, `|` or `~`](../concepts/hilbert/constraints.md#combine-conditions). Previously, nesting a constraint could hide an invalid site index. ([Issue #12](https://github.com/waleed-sh/neuraLQX/issues/12), [PR #18](https://github.com/waleed-sh/neuraLQX/pull/18))
- [`LinearConstraint`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.LinearConstraint) now requires integer site indices. Previously, a fractional index such as `0.75` silently selected site `0`. Weights and targets can still be fractional. ([Issue #13](https://github.com/waleed-sh/neuraLQX/issues/13), [PR #19](https://github.com/waleed-sh/neuraLQX/pull/19))
- [`ExplicitLocalSpace`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.ExplicitLocalSpace) now rejects `NaN` and duplicate basis labels. This includes distinct values that become equal at the precision JAX uses to store them. ([Issue #14](https://github.com/waleed-sh/neuraLQX/issues/14), [PR #20](https://github.com/waleed-sh/neuraLQX/pull/20))
- [`LocalRange.contains`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.LocalRange.contains) now limits the tolerance for floating-point roundoff according to the grid spacing. Previously, a range with a large starting value could accept points halfway between adjacent labels. Symbolic diagnostics use the same tolerance. ([Issue #15](https://github.com/waleed-sh/neuraLQX/issues/15), [PR #21](https://github.com/waleed-sh/neuraLQX/pull/21))
- [`numbers_to_states`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.DiscreteHilbertSpace.numbers_to_states) now rejects non-integer and out-of-range labels by default for product bases and exact SU(2) bases. Previously, an invalid label could silently decode to a valid state. ([Issue #16](https://github.com/waleed-sh/neuraLQX/issues/16), [PR #22](https://github.com/waleed-sh/neuraLQX/pull/22))

### Deprecations {#v2-0-1-deprecations}

None

### Experimental {#v2-0-1-experimental}

None
