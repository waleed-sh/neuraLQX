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


"""Recover a custom Linen wavefunction by supplying its architecture.

A small Gaussian model learns the electric stiffness on a single loop.
The source class defines the functional form. Its trained coefficient
comes from the checkpoint and controls the suppression of unit flux.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import optax
from flax import linen as nn

import neuralqx as nqx


class FluxEnvelope(nn.Module):
    """Use one positive stiffness for all links in a charge network."""

    @nn.compact
    def __call__(self, configurations):
        """Return the log of a Gaussian amplitude."""
        # Optimise the logarithm so the stiffness stays positive.
        log_stiffness = self.param("log_stiffness", nn.initializers.constant(-2.0), ())
        # Sum the electric energy in each configuration.
        electric = jnp.sum(configurations**2, axis=-1)
        # Halve the exponent because this is an amplitude.
        return -0.5 * jnp.exp(log_stiffness) * electric


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Wrap the custom Linen model with fixed initialisation and sampling seeds.
    state = nqx.vqs.VariationalState(
        sampler,
        FluxEnvelope(),
        n_samples=512,
        n_discard_per_chain=16,
        seed=8,
        sampler_seed=11,
    )
    # Construct the Abelian plaquette observables.
    model = nqx.lqx.LqxWCL1D(space)
    # Choose the first link as the electric coordinate.
    charge = model.number(0)
    # Let the electric and curvature terms set the optimal width.
    energy = model.curvature_constraint + 0.8 * (charge @ charge)
    # Use Adam to adapt the single coefficient.
    driver = nqx.driver.VMC(energy, optax.adam(0.06), variational_state=state)
    # Narrow the envelope over a short training run.
    driver.run(30, show_progress=False)

    # Keep the intermediate archive for the duration of this example.
    with TemporaryDirectory() as directory:
        # Save the trained coefficient along with the built-in sampler.
        path = state.save(Path(directory) / "envelope.nqx")
        # Provide the Python implementation when rebuilding the model.
        restored = nqx.vqs.VariationalState.from_file(path, model=FluxEnvelope())

    # Start with the vacuum and a unit excitation of the free link.
    seeds = (
        jnp.zeros((2, space.size), dtype=space.dtype)
        .at[1, space.topology.free[0]]
        .set(1)
    )
    # Close the unit loop by solving for its other three charges.
    configurations = space.reimpose_gauge_fixing(seeds)
    # Evaluate both log amplitudes in the restored wavefunction.
    vacuum, loop = restored.log_value(configurations)
    # Cancel the normalisation in the ratio of Born probabilities.
    print(f"P(unit loop) / P(vacuum) = {jnp.exp(2 * (loop - vacuum).real):.5f}")


if __name__ == "__main__":
    main()
