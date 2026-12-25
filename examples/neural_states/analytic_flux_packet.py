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


"""Wrap a complex Gaussian flux packet as a variational state.

A linear phase in the charge basis changes the expectation of the
holonomy. Follow the real and imaginary parts as the phase winds while
keeping the electric flux distribution fixed.
"""

import jax.numpy as jnp

import neuralqx as nqx


def log_packet(parameters, states):
    """Return one complex log amplitude per configuration."""
    # Read the charge on the only link.
    q = states[..., 0]
    # Combine the Gaussian envelope with a linear phase.
    return -0.5 * (q / parameters["width"]) ** 2 + 1j * parameters["angle"] * q


def main():
    # Use one link to isolate the conjugate angle and charge.
    graph = nqx.graph.Graph([((0, 0, 0), (1, 0, 0))], is_planar=True)
    # Keep the Gaussian tails well inside the available charges.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=6)
    # Build the unit translation in the cyclic charge basis.
    shift = nqx.lqx.LqxWCL1D(space).get_holonomy(0).to_dense()

    # Vary the phase increment per unit charge.
    for angle in (0.0, jnp.pi / 4, jnp.pi / 2, jnp.pi):
        # Supply the packet directly as a function of its parameters.
        state = nqx.vqs.VariationalState(
            hilbert=space,
            apply_fn=log_packet,
            parameters={"width": jnp.array(1.2), "angle": jnp.asarray(angle)},
            seed=1,
        )
        # Normalise over the entire finite basis.
        vector = state.to_array(max_states=13)
        # Measure the complex mean of the elementary translation.
        mean = jnp.vdot(vector, shift @ vector)
        # The phase rotates the holonomy expectation.
        print(
            f"angle/pi = {angle / jnp.pi:.2f}   <U> = {mean.real:+.5f} {mean.imag:+.5f}i"
        )


if __name__ == "__main__":
    main()
