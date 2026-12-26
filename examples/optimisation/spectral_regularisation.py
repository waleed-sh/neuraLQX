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


"""Resolve the effect of small metric eigenvalues on an SR direction.

A gauge invariant plaquette has only five possible configurations. Its
neural ansatz has many more parameters. Compare hard and smooth spectral
cutoffs on the same sampled metric and energy gradient.
"""

import jax.numpy as jnp
import optax

import jax
import neuralqx as nqx


def main():
    # Arrange four links in cyclic order around a square.
    a, b, c, d = (0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)
    # Orient every link in the direction of increasing circulation.
    graph = nqx.graph.Graph([(a, b), (b, c), (c, d), (d, a)], is_planar=True)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Work with one U(1) charge per link.
    model = nqx.lqx.LqxWCL1D(space)
    # Build the unit electric energy on each link.
    charges = [model.number(edge) for edge in graph.edges]
    # Combine the squared fluxes into a single observable.
    electric = nqx.operator.SumOperator(tuple(q @ q for q in charges))
    # Balance the electric cost against cyclic plaquette translation.
    hamiltonian = 0.2 * electric + model.curvature_constraint
    # Initialise a real restricted Boltzmann machine.
    network = nqx.nn.RBM(space.size, hidden_features=12, complex_output=False, rngs=7)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Retain 32 samples per chain after equilibration.
    state = nqx.vqs.VariationalState(
        sampler, network, n_samples=512, n_discard_per_chain=24, sampler_seed=11
    )

    # Estimate a gradient and keep its corresponding sample batch.
    stats, gradient = state.expect_and_grad(hamiltonian)
    # Use an unshifted dense Jacobian so all suppression comes from the solver.
    metric = nqx.optimizer.qgt_jacobian_dense(state, diag_shift=0.0)
    # Compare two ways of filtering directions with little metric weight.
    hard, _ = nqx.optimizer.solver.pinv(metric, gradient, rtol=1e-3)
    # Suppress nearby modes smoothly around the same relative scale.
    smooth, _ = nqx.optimizer.solver.pinv_smooth(
        metric, gradient, rtol=1e-7, rtol_smooth=1e-3
    )
    # Use the original gradient to evaluate the first-order energy decrease.
    print(f"Initial energy = {stats.mean.real:.5f}")
    # Each direction is expressed in the parameter tree of the neural state.
    for label, direction in [("hard", hard), ("smooth", smooth)]:
        # Take the real inner product of the gradient and descent direction.
        slope = -sum(
            jnp.vdot(g, d).real
            for g, d in zip(
                jax.tree.leaves(gradient), jax.tree.leaves(direction), strict=True
            )
        )
        # A larger parameter norm need not produce a steeper descent.
        print(
            f"{label:6}   norm = {optax.global_norm(direction):.5f}   energy slope = {slope:+.5f}"
        )


if __name__ == "__main__":
    main()
