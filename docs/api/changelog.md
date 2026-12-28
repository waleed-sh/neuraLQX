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

### Deprecations {#v2-0-1-deprecations}

None

### Experimental {#v2-0-1-experimental}

None
