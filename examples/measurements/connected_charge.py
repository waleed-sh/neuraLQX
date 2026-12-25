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


"""Measure connected probabilities on a charge network.

A joint colour projector counts two adjacent links carrying a prescribed
flux. Subtract the product of the two marginal probabilities to isolate
the connected part of the correlation.
"""

import jax.numpy as jnp

import neuralqx as nqx
from neuralqx.operator.prebuilt import ColoringOperator
from neuralqx.operator.prebuilt import n_point_function


def log_amplitude(parameters, states):
    """Evaluate the electric Gaussian in the charge basis."""
    # Use one trainable stiffness for all charge components.
    return -0.5 * parameters["alpha"] * jnp.sum(states**2, axis=-1)


def main():
    # Two neighbouring squares let the centre link fluctuate independently of an outer link.
    graph = nqx.graph.Grid2D(2, 3)
    # Solve the cyclic Gauss relations before sampling the physical space.
    space = nqx.hilbert.U1GaugeInvariantHilbert(graph, cutoff=2, auto_constraint=True)
    # Update one free flux and reconstruct the dependent charges.
    sampler = nqx.sampler.MetropolisU1Gauge(space, n_chains=16, n_edges=1, sweep_size=2)
    # Weight charge networks by their total squared flux.
    state = nqx.vqs.VariationalState(
        sampler,
        apply_fn=log_amplitude,
        parameters={"alpha": jnp.array(0.18)},
        n_samples=8192,
        n_discard_per_chain=48,
        sampler_seed=43,
    )
    # Choose the first outer edge and the shared middle edge.
    i, j = 0, graph.edge_to_index(((0, 1, 0), (1, 1, 0)))
    # Project separately onto the neutral colour of each edge.
    left = ColoringOperator(space, site=i, charge_vector=(0,))
    # Use the same colour on the shared edge.
    middle = ColoringOperator(space, site=j, charge_vector=(0,))
    # Count simultaneous occurrences with an n-point operator.
    pair = n_point_function(
        space, ColoringOperator, edges=(i, j), charge_vectors=((0,), (0,))
    )
    # Measure all three observables on a shared batch.
    p_left, p_middle, p_both = [
        state.expect(op).mean.real for op in (left, middle, pair)
    ]
    # Subtract the disconnected contribution from the joint probability.
    print(
        f"P(both neutral) = {p_both:.5f}   connected part = {p_both - p_left * p_middle:+.5f}"
    )


if __name__ == "__main__":
    main()
