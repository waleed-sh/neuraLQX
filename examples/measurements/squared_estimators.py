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


"""Compare two Monte Carlo estimators of the same squared residual.

For a full-support state, the local squared norm and the explicit
operator product have the same expectation. Their fluctuations differ.
Use a shared sample to measure the difference in estimator variance.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Combine a charge and a translation into a non-Hermitian action.
    model = nqx.lqx.LqxWCL1D(space)
    # The translation acts first on a ket.
    action = model.number(0) @ model.get_holonomy(0)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Sample a broad wavefunction with nonzero amplitude on every charge.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(0.25)},
        n_samples=8192,
        n_discard_per_chain=32,
        sampler_seed=6,
    )
    # Compare a one-step norm with the two-step product on identical samples.
    for label, operator in [
        ("factorised", action.squared()),
        ("product", action.adjoint @ action),
    ]:
        # Each expectation reuses the state's cached configurations.
        result = state.expect(operator)
        # This variance describes the estimator and depends on the chosen representation.
        print(
            f"{label:10}   mean = {result.mean.real:.5f} ± {result.error_of_mean:.5f}   variance = {result.variance:.5f}"
        )


if __name__ == "__main__":
    main()
