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


"""Recover a rare charge probability from a broader sampling distribution.

An exponent below two increases the frequency of large electric fluxes.
Compare the raw proposal frequency with the reweighted Born probability
and measure how concentrated the importance weights are.
"""

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.operator.prebuilt import ChargeColoringOperator


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Sample the absolute amplitude instead of its square.
    policy = nqx.sampler.ImportanceSampling(exponent=1.0, adaptive=False)
    # Use the fixed policy on every local chain.
    sampler = nqx.sampler.MetropolisLocal(
        space, n_chains=16, importance_sampling=policy
    )
    # Prepare a narrow distribution peaked at zero charge.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(1.0)},
        n_samples=8192,
        n_discard_per_chain=64,
        sampler_seed=29,
    )
    # Project onto the positive cutoff on one link.
    event = ChargeColoringOperator(space, site=0, charge=2)
    # The variational state applies the density correction automatically.
    estimate = state.expect(event)
    # Compare the proposal frequency on exactly the same batch.
    raw = jnp.mean(state.samples[..., 0] == 2)
    # Quantify weight concentration without an autocorrelation correction.
    weight_ess = 1 / jnp.sum(state.sample_weights**2)
    # Separate the proposal frequency from the physical probability.
    print(
        f"Raw frequency = {raw:.5f}   Born probability = {estimate.mean.real:.5f} ± {estimate.error_of_mean:.5f}"
    )
    # Report a weight-only effective count.
    print(f"Weight effective sample size = {weight_ess:.0f} of {state.n_samples}")


if __name__ == "__main__":
    main()
