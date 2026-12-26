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


"""Differentiate a flux polarisation with respect to a bias.

Tilt a Gaussian wavefunction by a real field coupled to the first
charge. Measure the polarisation and its response to a further change
of the bias through the variational gradient.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_wave(parameters, states):
    """Bias one link in an otherwise symmetric product state."""
    # Add a linear tilt to the confining quadratic potential.
    return parameters["bias"] * states[..., 0] - 0.3 * jnp.sum(states**2, axis=-1)


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Assign a cyclic charge from -2 through 2 to each link.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=2)
    # Read the polarisation from the first directed edge.
    flux = nqx.lqx.LqxWCL1D(space).number(0)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Sweep the field into the region where the cutoff limits the response.
    for bias in (0.0, 0.5, 1.0, 2.0):
        # Sample the biased trial state with a reproducible random stream.
        state = nqx.vqs.VariationalState(
            sampler,
            apply_fn=log_wave,
            parameters={"bias": jnp.asarray(bias)},
            n_samples=4096,
            n_discard_per_chain=32,
            sampler_seed=23,
        )
        # Obtain the observable and its variational derivative together.
        stats, gradient = state.expect_and_grad(flux)
        # Read the slope with respect to the real bias parameter.
        print(
            f"bias = {bias:.1f}   <q> = {stats.mean.real:+.4f}   derivative = {gradient['bias']:.4f}"
        )


if __name__ == "__main__":
    main()
