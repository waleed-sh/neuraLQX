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


"""Sample link occupations directly from a recurrent neural wavefunction.

Sequential conditional probabilities generate independent configurations.
Estimate the mean charge and the probability of an empty link by position.
"""

import jax.numpy as jnp

import jax
import neuralqx as nqx


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Permit positive, negative and zero flux.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Match the recurrent output categories to the local charge labels.
    network = nqx.nn.AutoregressiveRNN(
        space.size,
        hidden_features=16,
        local_states=tuple(space.local_space.all_values().tolist()),
        rngs=23,
    )
    # Draw complete strings in the autoregressive ordering.
    samples = network.sample(jax.random.key(24), n_samples=4096)
    # Average the charge independently on each link.
    means = jnp.mean(samples, axis=0)
    # Resolve the neutral probability as a separate observable.
    neutral = jnp.mean(samples == 0, axis=0)
    # Show the spatial profile in the generation order.
    for link in range(space.size):
        # A small mean can coexist with a large charged population.
        print(
            f"link = {link}   <q> = {means[link]:+.4f}   P(q=0) = {neutral[link]:.4f}"
        )


if __name__ == "__main__":
    main()
