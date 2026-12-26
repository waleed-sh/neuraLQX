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


"""Learn a flat Abelian BF state on a square.

Minimise the loop defect on the gauge invariant basis. A flat state
has equal probabilities for the five allowed circulating charges.
Use a fresh final batch to display the learned distribution.
"""

import jax.numpy as jnp
import optax

import neuralqx as nqx


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint

    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Measure the curvature of the initial wavefunction.
    initial = state.expect(curvature)
    # Give Adam a moderate learning rate for this small basis.
    optimizer = optax.adam(learning_rate=0.01)
    # Train against the loop defect, which already measures a squared difference.
    driver = nqx.driver.VMC(
        curvature, optimizer, variational_state=state, loss_name="Curvature"
    )
    # Carry out a short optimisation with fixed network and sampler seeds.
    driver.run(60, show_progress=False)

    # Increase the number of draws for the final measurement.
    state.n_samples = 8192
    # Estimate the residual with the updated wavefunction.
    final = state.expect(curvature)
    # Show the change in flatness.
    print(
        f"Initial curvature = {initial.mean.real:.6f}   final curvature = {final.mean.real:.6f} ± {final.error_of_mean:.6f}"
    )
    # Resolve the final Born probabilities by circulation.
    for q in range(-2, 3):
        # All four links have the same charge on this oriented ring.
        print(
            f"flux = {q:+d}   probability = {jnp.mean(state.samples[..., 0] == q):.4f}"
        )


if __name__ == "__main__":
    main()
