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


"""Choose a step size from a target distance between quantum states.

Measure the length of an energy gradient with a matrix-free quantum
geometric tensor. Rescale it to a prescribed small distance and measure
the actual change in fidelity on the complete basis.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use a product space small enough for a final fidelity measurement.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Sum the elementary loop defects of the Abelian BF model.
    model = nqx.lqx.LqxWCL1D(space)
    # Use the positive curvature constraint directly as the objective.
    curvature = model.curvature_constraint
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Use independent chains with local label replacements.
    sampler = nqx.sampler.MetropolisLocal(space, n_chains=16)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Save the initial normalised amplitudes before updating parameters.
    before = state.to_array(max_states=81)
    # Differentiate the mean loop defect.
    _, gradient = state.expect_and_grad(curvature)
    # Build the physical metric without numerical regularisation.
    metric = nqx.optimizer.qgt_onthefly(state, diag_shift=0.0)
    # Compute the matrix-free product in the original parameter layout.
    product = metric @ gradient
    # Contract the metric with the gradient on both sides.
    length_squared = sum(
        jnp.vdot(g, p).real
        for g, p in zip(
            jax.tree.leaves(gradient), jax.tree.leaves(product), strict=True
        )
    )
    # Target a small Fubini-Study displacement in radians.
    target = 0.02
    # Scale a downhill step by its sampled metric length.
    scale = target / jnp.sqrt(length_squared)
    # Apply the same scalar step size to every parameter leaf.
    state.parameters = jax.tree.map(
        lambda p, g: p - scale * g, state.parameters, gradient
    )
    # Measure the resulting angle without sampling the overlap.
    after = state.to_array(max_states=81)
    # Projective distance is insensitive to an overall phase.
    angle = jnp.arccos(jnp.clip(jnp.abs(jnp.vdot(before, after)), 0, 1))
    # The metric prediction is local and uses a finite Monte Carlo batch.
    print(f"Target angle = {target:.5f}   measured angle = {angle:.5f} radians")


if __name__ == "__main__":
    main()
