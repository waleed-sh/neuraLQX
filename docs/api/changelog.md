---
title: Changelog
---

# Change Log {#change-log}

!!! note "Changelog for v1.X"

    For earlier releases, see the [v1.X changelog archived with v1.1.3](https://neuralqx.readthedocs.io/en/v1.1.3/change_log.html).

## neuraLQX v2.1.0 (Unreleased) {#neuralqx-v2-1-0}

### Breaking changes {#v2-1-0-breaking-changes}

- Comparing two [`AmplitudeExpr`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr) objects with `==` or `!=` now returns a [`PredicateExpr`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.PredicateExpr). Python truth tests on ordering comparisons and compound predicates now raise `TypeError`. Use `&`, `|` and `~` to [combine symbolic conditions](../concepts/operators/symbolic/conditions.md#compose-logical-expressions). ([PR #10](https://github.com/waleed-sh/neuraLQX/pull/10))

### New features {#v2-1-0-new-features}

- [`AmplitudeExpr.same_as`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr.same_as) compares the structure of two expressions and returns a Python `bool`. Use `left.same_as(right)` in place of `(left == right) is True`. Dictionary keys and sets still use structural equality. ([PR #10](https://github.com/waleed-sh/neuraLQX/pull/10))
- [`QuantumFluctuation`](public/neuralqx/operator/index.md#neuralqx.operator.QuantumFluctuation) measures quantum variances and connected correlations. With two operators, you can choose an ordered or symmetrized product. You can [optimise these quantities](../concepts/operators/quantum-fluctuations.md#optimise-a-fluctuation) or use `jackknife=True` to [estimate bias and uncertainty](../concepts/operators/quantum-fluctuations.md#read-the-uncertainty) across independent chains. ([Issue #33](https://github.com/waleed-sh/neuraLQX/issues/33), [PR #34](https://github.com/waleed-sh/neuraLQX/pull/34))
- [`U1GaugeInvariantHilbert`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.U1GaugeInvariantHilbert) now converts between [physical charge configurations and integer labels](../concepts/hilbert/u1.md#number-the-physical-basis) without enumerating the full basis. Each label encodes the independent edge charges. Decoding it reconstructs the dependent charges. ([Issue #40](https://github.com/waleed-sh/neuraLQX/issues/40), [PR #43](https://github.com/waleed-sh/neuraLQX/pull/43))
- [`nqx.exact.full_ed`](public/neuralqx/exact/index.md#neuralqx.exact.full_ed) computes the [full spectrum](../concepts/operators/exact.md#full-spectrum-on-a-jax-device) of a Hermitian operator on a single JAX device. Set `compute_eigenvectors=True` to also obtain an orthonormal eigenbasis. ([Issue #41](https://github.com/waleed-sh/neuraLQX/issues/41), [PR #44](https://github.com/waleed-sh/neuraLQX/pull/44))
- [`nqx.exact.lanczos_ed`](public/neuralqx/exact/index.md#neuralqx.exact.lanczos_ed) uses a [sparse CPU solver](../concepts/operators/exact.md#lowest-energies-on-the-cpu) to find the lowest `k` eigenvalues of a Hermitian operator, counting multiplicity. It returns the eigenvalues and, optionally, the corresponding eigenvectors as NumPy arrays. ([Issue #42](https://github.com/waleed-sh/neuraLQX/issues/42), [PR #45](https://github.com/waleed-sh/neuraLQX/pull/45))

### Changes {#v2-1-0-changes}

- The [GPU installation guide](../distributed/single-gpu.md#using-an-existing-gpu-runtime) now explains how to reuse a working JAX GPU backend in Google Colab and avoid installing a second CUDA plugin. ([PR #8](https://github.com/waleed-sh/neuraLQX/pull/8))
- [`AmplitudeExpr.same_as`](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.AmplitudeExpr.same_as) now compares each pair of shared subexpressions once. This avoids exponential work when comparing expressions built by repeated squaring. ([Issue #26](https://github.com/waleed-sh/neuraLQX/issues/26), [PR #31](https://github.com/waleed-sh/neuraLQX/pull/31))
- When the single-device VQS connection tests fail, GitHub Actions now summarises the failures and includes the JUnit report in the CPU job artifacts when available. ([Issue #27](https://github.com/waleed-sh/neuraLQX/issues/27), [PR #32](https://github.com/waleed-sh/neuraLQX/pull/32))
- With `show_progress=True`, [variational drivers](../concepts/drivers/running.md#progress-records-and-return-values) now check whether to refresh the objective every five steps (`progress_every=5`) and use a minimum display interval of 0.1 seconds (`progress_min_interval=0.1`). Optimisation steps and measurements run at the same frequency as before.
- When every site has exactly two allowed values, [`MetropolisLocal`](public/neuralqx/sampler/index.md#neuralqx.sampler.MetropolisLocal) now proposes the other value directly, even when the pair varies by site. For explicit pairs, this avoids searching a table and drawing a random index for the only possible replacement. ([Issue #35](https://github.com/waleed-sh/neuraLQX/issues/35), [PR #37](https://github.com/waleed-sh/neuraLQX/pull/37))
- For [symbolic operators](public/neuralqx/operator/symbolic/index.md#neuralqx.operator.symbolic.CompiledOperator) compiled with `deduplicate_connected_components=False`, variational estimators can now combine [repeated diagonal emissions](../concepts/operators/symbolic/emissions.md#repeated-targets-and-output-capacity) into one connection before evaluating the wavefunction. This saves work for products such as `H @ H` while preserving the individual connections returned by [`get_conn_padded()`](public/neuralqx/operator/index.md#neuralqx.operator.ComputationalOperator.get_conn_padded). ([Issue #36](https://github.com/waleed-sh/neuraLQX/issues/36), [PR #38](https://github.com/waleed-sh/neuraLQX/pull/38))

### Bug fixes {#v2-1-0-bug-fixes}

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
- [`states_to_numbers`](public/neuralqx/hilbert/index.md#neuralqx.hilbert.DiscreteHilbertSpace.states_to_numbers) with `validate=True` now works under `jax.jit` and `jax.vmap` for product bases and exact SU(2) bases. Exact SU(2) ranking also rejects configurations missing from the enumerated basis. ([Issue #23](https://github.com/waleed-sh/neuraLQX/issues/23), [PR #28](https://github.com/waleed-sh/neuraLQX/pull/28))
- [`FunctionalRule`](public/neuralqx/sampler/index.md#neuralqx.sampler.FunctionalRule) now distinguishes all four callbacks when JAX caches a compiled rule. Previously, rules that shared a transition function could use the wrong callback to initialise or reset a chain or draw a random state. ([Issue #24](https://github.com/waleed-sh/neuraLQX/issues/24), [PR #29](https://github.com/waleed-sh/neuraLQX/pull/29))
- [Model adapters](../developers/networks/parameters.md) now distinguish different computations even when their hashes match. Previously, a hash collision between static JAX arguments could cause a model to reuse code compiled for another model. ([Issue #25](https://github.com/waleed-sh/neuraLQX/issues/25), [PR #30](https://github.com/waleed-sh/neuraLQX/pull/30))

### Deprecations {#v2-1-0-deprecations}

None

### Experimental {#v2-1-0-experimental}

None
