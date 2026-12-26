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


"""Export complex amplitudes with their charge configurations to NumPy.

Saving the basis beside the state vector preserves the meaning of each
coefficient. Reopen the archive using only NumPy to obtain a marginal
distribution for the electric flux. Use enumeration only for small bases.
"""

from pathlib import Path
from tempfile import mkdtemp

import numpy as np

import neuralqx as nqx


def main():
    # Create a square with one plaquette and four oriented links.
    graph = nqx.graph.Grid2D(2, 2)
    # Use three charge labels per edge for a basis of 81 configurations.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=1)
    # Give the wavefunction independent log-magnitude and phase outputs.
    network = nqx.nn.MLP(
        space.size,
        hidden_features=(8, 8),
        activation="tanh",
        complex_output=True,
        rngs=7,
    )
    # Use exact enumeration for the small product basis.
    state = nqx.vqs.VariationalState(hilbert=space, model=network, seed=10)
    # Retain the basis labels in the order used to assemble the vector.
    basis = np.asarray(space.all_states(max_states=81))
    # Evaluate the normalised complex coefficients in the same order.
    amplitudes = np.asarray(state.to_array(max_states=81))
    # Reserve a directory so subsequent exports preserve earlier results.
    directory = Path(mkdtemp(prefix="charge_basis_", dir="."))
    # Give the portable archive a descriptive filename.
    path = directory / "wavefunction.npz"
    # Store numerical arrays that can be read without Python object pickles.
    np.savez_compressed(path, basis=basis, amplitudes=amplitudes)

    # Analyse the saved data without rebuilding the neural network.
    with np.load(path, allow_pickle=False) as archive:
        # Read the first link label from each basis configuration.
        first_link = archive["basis"][:, 0]
        # Convert the complex amplitudes to Born probabilities.
        probabilities = np.abs(archive["amplitudes"]) ** 2

    # Sum over all the unobserved charges.
    for q in np.unique(first_link):
        # Display the marginal probability for each allowed charge.
        print(f"q = {q:+d}    probability = {probabilities[first_link == q].sum():.5f}")
    # Share the location of the basis and the full wavefunction.
    print(f"Saved amplitudes in {path.resolve()}")


if __name__ == "__main__":
    main()
