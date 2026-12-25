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


"""Measure correlations between neighbouring plaquettes.

Sample only cyclic gauge invariant networks on a two-square strip.
The free edge charges describe the two circulations. Compare their
covariance with the fluctuations on the common link.
"""

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


def main():
    # Build two squares sharing a single central edge.
    graph = nqx.graph.Grid2D(2, 3)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Weight a configuration by the electric energy of all seven links.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(0.25)},
        n_samples=8192,
        n_discard_per_chain=64,
        sampler_seed=42,
    )
    # Extract the two independent link coordinates from each charge network.
    fluxes = np.asarray(state.samples)[..., list(space.topology.free)].reshape(-1, 2)
    # Locate the common link geometrically.
    shared = graph.edge_to_index(((0, 1, 0), (1, 1, 0)))
    # Resolve the covariance carried by the two circulations.
    print("Free-flux covariance matrix\n", np.cov(fluxes.T).round(4))
    # Use the stored cyclic charge on the shared edge, including wrapping.
    print(f"Shared-link variance = {state.samples[..., shared].var():.4f}")


if __name__ == "__main__":
    main()
