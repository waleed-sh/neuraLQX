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


"""Remove adjacent excitations with a diagonal projector.

A nearest-neighbour blockade forbids two occupied sites on consecutive
links. Compare the occupation profile of a neural state before and
after the exclusion, including the two ends of the open chain.
"""

import jax.numpy as jnp
import numpy as np

import jax
import neuralqx as nqx
from neuralqx.nn.projectors import DiagonalProjector


class Blockade(DiagonalProjector, register=False):
    """Keep only configurations with isolated excitations."""

    def keep(self, states):
        # Two adjacent occupations can never sum to more than one.
        return jnp.all(states[..., 1:] + states[..., :-1] <= 1, axis=-1)


def main():
    # Place six link variables in order along an open chain.
    graph = nqx.graph.Graph(
        [((i, 0, 0), (i + 1, 0, 0)) for i in range(6)], is_planar=True
    )
    # Represent ground and excited levels by binary labels.
    space = nqx.hilbert.HomogeneousHilbert(
        graph, nqx.hilbert.ExplicitLocalSpace((0, 1))
    )
    # Prepare log amplitudes over all possible excitation patterns.
    model = nqx.nn.RBM(space.size, hidden_features=10, complex_output=False, rngs=12)
    # Apply the mask to the same parameters.
    blocked = Blockade()(model)
    # Sum exactly over the six binary variables.
    basis = space.all_states(max_states=64)

    # Condition the occupations on the allowed support.
    for label, network in [("unrestricted", model), ("blockade", blocked)]:
        # Exponentiate the masked amplitudes with stable normalisation.
        weights = jax.nn.softmax(2 * network(basis).real)
        # Each entry gives the probability of excitation at that position.
        print(
            f"{label:12}   occupation profile = {np.asarray(weights @ basis, dtype=float).round(4)}"
        )


if __name__ == "__main__":
    main()
