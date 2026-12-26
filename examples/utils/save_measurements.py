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


"""Store several flux observables as one measurement archive.

Record the first and second moments for each link in a U(1) strip.
Recover them with a fresh template and compute the variance profile
without running the sampler again.
"""

from pathlib import Path
from tempfile import mkdtemp

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.utils.io.serialization import load_pytree
from neuralqx.utils.io.serialization import save_pytree


def main():
    # Create two plaquettes sharing an internal link.
    graph = nqx.graph.Grid2D(2, 3)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Represent the log amplitude by a real two-layer network.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(12, 12),
        activation="tanh",
        complex_output=False,
        rngs=7,
    )
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Use a longer production run for the seven link observables.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=4096, n_discard_per_chain=32, sampler_seed=14
    )
    # Combine the time and chain axes while retaining the graph's edge order.
    charges = state.samples.reshape(-1, space.size).astype(jnp.float32)
    # Record the raw moments so a later analysis can centre them.
    moments = {"mean": charges.mean(axis=0), "second": (charges**2).mean(axis=0)}
    # Give the archive its own directory in the working directory.
    directory = Path(mkdtemp(prefix="electric_", dir="."))
    # Keep the measurement layout and sample count with the arrays.
    path = save_pytree(
        directory / "moments.nqx",
        moments,
        metadata={"samples": len(charges), "geometry": "2 by 3 grid", "cutoff": 2},
    )

    # Prepare a zero array with one entry per link for each observable.
    target = {
        key: jnp.zeros(space.size, dtype=jnp.float32) for key in ("mean", "second")
    }
    # Load the moments without constructing a new variational state.
    saved = load_pytree(path, target)
    # Subtract the squared first moment to obtain the connected fluctuation.
    variance = saved["second"] - saved["mean"] ** 2
    # Label the variance profile by the graph edge indices.
    for edge, value in enumerate(variance):
        # Report the empirical variance in charge units squared.
        print(f"edge {edge:2d}    flux variance = {value:.5f}")
    # Preserve the location for an independent analysis.
    print(f"Saved moments in {path.resolve()}")


if __name__ == "__main__":
    main()
