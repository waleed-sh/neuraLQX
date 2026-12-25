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


"""Load an area spectrum without reading the full spin network basis.

The basis is useful for later matrix elements, but a histogram of the
area only needs the eigenvalues. Give each dataset a separate top-level
name to allow this smaller read.
"""

from pathlib import Path
from tempfile import TemporaryDirectory

import jax.numpy as jnp
import numpy as np

import neuralqx as nqx
from neuralqx.utils.io.serialization import inspect_checkpoint
from neuralqx.utils.io.serialization import load_subtree
from neuralqx.utils.io.serialization import save_pytree


def main():
    # Create a spatial K5 graph with reproducible vertex orientations.
    graph = nqx.graph.K5Graph(random_embedding=True, random_embedding_seed=731)
    # Enumerate the spin network basis at the spin-one-half cutoff.
    space = nqx.hilbert.SU2Hilbert(graph, two_j_max=1, exact=True)
    # Count punctures through the surface around the first vertex.
    surface = graph.edges_at(graph.vertices[0])
    # Form the diagonal area observable in unit flux scale.
    area = nqx.lqx.LqxSU2(space, flux_scale=1.0).get_area(surface)
    # Generate the allowed link and recoupling labels.
    basis = space.all_states(max_states=1000)
    # Extract the nonzero matrix elements in each basis row.
    _, elements = area.get_conn_padded(basis)
    # Store the basis and the eigenvalues under separate keys.
    data = {"basis": basis, "surface_area": elements.sum(axis=-1).real}
    # Keep the intermediate archive out of the working directory.
    with TemporaryDirectory() as directory:
        # Save both datasets in a single file.
        path = save_pytree(Path(directory) / "geometry.nqx", data)
        # Inspect the array layout before allocating the analysis buffer.
        manifest = inspect_checkpoint(path)
        # Select the single array belonging to the surface.
        spec = manifest["metadata"]["subtrees"]["surface_area"]["leaves"][0]
        # Allocate a matching array without referring to the original basis.
        target = jnp.empty(spec["shape"], dtype=spec["dtype"])
        # Read just the eigenvalues using the manifest already in memory.
        spectrum = load_subtree(path, "surface_area", target, manifest=manifest)

    # Bin eigenvalues at a precision that merges roundoff differences.
    levels, counts = np.unique(np.round(np.asarray(spectrum), 6), return_counts=True)
    # Compare surface areas for a uniform mixture of the saved basis states.
    for level, count in zip(levels, counts, strict=True):
        # Convert multiplicities to probabilities in that mixture.
        print(f"area = {level:.6f}    probability = {count / len(spectrum):.5f}")


if __name__ == "__main__":
    main()
