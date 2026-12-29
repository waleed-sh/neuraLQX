<!--
Copyright (c) 2026 The neuraLQX Authors - All rights reserved.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

   http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

# Quantum fluctuations and connected correlations

Two states can have the same mean charge and very different charge fluctuations. A state with charge zero on an edge and an equal superposition of charges $-1$ and $+1$ both have mean zero. Their charge variances are zero and one, respectively.

Use [`QuantumFluctuation`](../../api/public/neuralqx/operator/index.md#neuralqx.operator.QuantumFluctuation) to measure that spread or to ask how two observables fluctuate together. The state estimates the moments on one common sample batch. The result depends on the state, so the wrapper has no matrix of its own.

## Measure the charge spread

For a Hermitian observable $A$, the variance is $\langle A^2\rangle-\langle A\rangle^2$. The example uses two edges of a triangle. Each edge of the [U(1) Hilbert space](../../api/public/neuralqx/hilbert/index.md#neuralqx.hilbert.U1Hilbert) can carry charge $-1$, $0$ or $+1$. We leave the edges unconstrained so we can vary their correlation independently of a gauge condition.

The trial wavefunction is $\psi_g(q)=\exp(g q_0 q_1)$. At $g=0$ the two charges are independent and uniform. Positive $g$ favours equal signs, while the mean of either charge remains zero by symmetry.

```python
import jax.numpy as jnp
import neuralqx as nqx
from neuralqx.operator import QuantumFluctuation
from neuralqx.operator.prebuilt.wcl import NumberOperator

a, b, c = (0, 0, 0), (1, 0, 0), (0, 1, 0)
graph = nqx.graph.Graph([(a, b), (b, c), (c, a)], is_planar=True)
hilbert = nqx.hilbert.U1Hilbert(graph, cutoff=1)
q0 = NumberOperator(hilbert, edge=0)
q1 = NumberOperator(hilbert, edge=1)

def log_amplitude(params, q):
    return params["g"] * q[..., 0] * q[..., 1]

state = nqx.vqs.VariationalState(
    nqx.sampler.MetropolisLocal(hilbert, n_chains=16),
    apply_fn=log_amplitude,
    parameters={"g": jnp.array(0.4)},
    n_samples=8192,
    n_discard_per_chain=32,
    seed=17,
)

spread = QuantumFluctuation(q0)
correlation = QuantumFluctuation(q0, q1)
print(state.expect(spread))
print(state.expect(correlation))
```

The [local Metropolis sampler](../../api/public/neuralqx/sampler/index.md#neuralqx.sampler.MetropolisLocal) supplies a batch to the [variational state](../../api/public/neuralqx/vqs/index.md#neuralqx.vqs.VariationalState). The second call reuses it. For a check on the scale of the results, sum the nine charge pairs with weights $\exp(2gq_0q_1)$. Five pairs have a zero charge, two have equal nonzero charges and two have opposite charges. This gives

$$
\operatorname{Var}(q_0) = \frac{2+4\cosh(2g)}{5+4\cosh(2g)},
\qquad C_{01} = \frac{4\sinh(2g)}{5+4\cosh(2g)}.
$$

At $g=0.4$ the two results are about $0.710$ and $0.343$. A finite Monte Carlo run fluctuates around these values.

## Choose the product ordering

With one action, the definition extends to non-Hermitian $A$ as the squared norm of the component of $A|\psi\rangle$ orthogonal to a normalised state $|\psi\rangle$,

$$
F(A) = \langle A^\dagger A\rangle - |\langle A\rangle|^2.
$$

With two actions, `QuantumFluctuation(A, B)` estimates

$$
C(A,B) = \langle AB\rangle - \langle A\rangle\langle B\rangle.
$$

Here $B$ acts first. For non-Hermitian $A$, passing `A` twice measures $\langle A^2\rangle-\langle A\rangle^2$, which can differ from $F(A)$. For Hermitian but noncommuting $A$ and $B$, the imaginary part of $C(A,B)$ is $\langle[A,B]\rangle/(2i)$. For example, the Pauli matrices $X$ and $Y$ in the $Z=+1$ eigenstate give $C(X,Y)=i$ and $C(Y,X)=-i$. Use `QuantumFluctuation(A, B, symmetrized=True)` to replace $AB$ by $(AB+BA)/2$. For Hermitian inputs this gives a real covariance, zero in the Pauli example.

For a Hermitian observable, use the single-argument form to request a real variance. An explicit ordered pair can retain imaginary sampling noise even when the exact mean is real.

Both actions must use the same Hilbert space. The default estimator follows the actual [matrix product](algebra.md), including paths through configurations where the wavefunction vanishes. A non-Hermitian action needs an adjoint for the one-argument form. Multiplying the two local values on each configuration generally gives the wrong product.

## Read the uncertainty

The `mean` in [`Stats`](../../api/public/neuralqx/vqs/index.md#neuralqx.vqs.Stats) is the physical fluctuation or correlation. Its `variance` measures the spread of the local contributions used to estimate that quantity. For the ordered pair under Born sampling, write $a$, $b$ and $c$ for the local estimates of $A$, $B$ and $AB$, and use bars for their sample means. The rows used for statistics are

$$
r = c - \bar b\,a - \bar a\,b + \bar a\,\bar b.
$$

Their mean is $\bar c-\bar a\,\bar b$. Their centred fluctuations include the correlations between the three estimates. The reported `error_of_mean` is a first-order estimate using the state's [chain diagnostics](../samplers/diagnostics.md). Importance sampling also accounts for the shared normalisation. An uncorrected sampling power other than two cannot be used for this measurement.

The product of two sample means has finite-sample bias. A first-order error can also be small when the leading fluctuations cancel. With at least two independent chains, check the result using a delete-one-chain jackknife.

```python
corrected = state.expect(correlation, jackknife=True)
print(corrected.mean, corrected.error_of_mean)
```

This refits all moments and the normalisation after omitting each chain. It replaces the mean with a bias-corrected estimate and the error with the jackknife standard error. The remaining fields describe the original joint series. If omitting one chain removes all the weight, the corrected mean and error are undefined. A noisy estimate of a positive quantum variance can be negative, especially after bias correction. The estimator leaves that value visible.

## Optimise a fluctuation

A small variance favours an eigenstate without selecting its eigenvalue. To favour aligned charges while penalising their spread, minimise $-\langle q_0 q_1\rangle + 0.1 F(q_0)$. Pass the terms together to [`VMC`](../../api/public/neuralqx/driver/index.md#neuralqx.driver.VMC) so they use the same samples and the preconditioner sees the combined gradient.

```python
import optax

loss = (-(q0 @ q1), 0.1 * spread)
stats, gradient = state.expect_and_grad(loss)
driver = nqx.driver.VMC(loss, optax.sgd(0.02), variational_state=state)
print(stats.mean, gradient["g"])
```

Use a real objective, such as a variance or a symmetrized pair of Hermitian observables. For an energy objective with a variance penalty, pass `(H, weight * QuantumFluctuation(H))` using the same Hermitian discrete operator object in both terms. The two terms can then share the action of `H` and one gradient calculation. The derivative includes the change in the sampling law and in the local action ratios. A covariance-only gradient omits the latter. Optimisation differentiates the ordinary estimate. The jackknife is available for measurements only.

## Control the cost of the product

Diagonal actions use centred values directly. A general product can have as many connections per configuration as the product of the two parent bounds. Use `chunk_size` to bound model batches and `operator_streaming=True` with `operator_streaming_chunk_size` to tile connected evaluations. The state retains its sample, operator and tensor layout. The centring means are global across the sample batch.

For a variance or a pair of Hermitian actions, `assume_full_support=True` uses action inner products, as in the [squared estimator](squared-estimators.md). It avoids constructing product rows. Use it only when every configuration contributing to those inner products is covered throughout the calculation. For example, $X|0\rangle=|1\rangle$ has norm one, but sampling $|0\rangle$ never visits $|1\rangle$. The default product correctly gives $F(X)=1$ in this state. Keep the default whenever the support is uncertain. States with an explicit projector require the default for off-diagonal actions.
