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


"""Plot triad and volume profiles along a spherically symmetric chain.

A local change of transverse flux changes the volume while the radial
triad depends only on the adjacent radial fluxes. Compare a uniform
transverse profile with one concentrated at the centre of the chain.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

import neuralqx as nqx


def main():
    # Create a radial chain with one transverse link at each vertex.
    graph = nqx.graph.HalfLadderGraph(10, connected=False)
    # Choose a cutoff that contains the full radial profile.
    space = nqx.hilbert.U1Hilbert(graph, cutoff=6)
    # Use a unit Barbero-Immirzi parameter for the radial triad.
    model = nqx.lqx.LqxSphericalBoSw(space, immirzi=1.0, delta=2)

    # Locate the radial variables in the flat configuration.
    radial = jnp.array([space.layout.edge_site(e) for e in graph.edges_k])
    # Set all transverse labels to one and increase radial flux in pairs of links.
    uniform = (
        jnp.ones(space.size, dtype=space.dtype)
        .at[radial]
        .set(1 + jnp.arange(len(radial), dtype=space.dtype) // 2)
    )
    # Raise just the central transverse label in the second geometry.
    peaked = uniform.at[space.layout.edge_site(graph.edges_mu[5])].set(3)
    # Prepare both geometries as a batch.
    states = jnp.stack([uniform, peaked])

    # Keep the radial indices attached to the interior vertices.
    positions = np.arange(2, len(graph.vertices_k) - 2)
    # Collect the local observables in radial order.
    triads, volumes = [], []
    # Sweep the vertices away from the boundary stencils.
    for vertex in model.inner_vertices:
        # Evaluate the radial triad on the pair of states.
        _, triad = model.spherical_Ex(vertex).get_conn_padded(states)
        # Use the unshifted volume convention for this comparison.
        _, volume = model.get_volume(vertex, shift=0).get_conn_padded(states)
        # The two states have the same radial labels.
        triads.append(float(triad[0, 0]))
        # Keep both volume profiles for the second panel.
        volumes.append(volume[:, 0])

    # Give the two observables a common radial coordinate.
    figure, axes = plt.subplots(2, 1, figsize=(7, 5), sharex=True, layout="constrained")
    # Draw the common radial triad.
    axes[0].plot(positions, triads, "o-", color="#006d77")
    # Label the triad in the model's dimensionless units.
    axes[0].set_ylabel("Radial triad")
    # Draw the two volumes using separate markers as well as colours.
    axes[1].plot(
        positions,
        np.asarray(volumes)[:, 0],
        "o-",
        color="#006d77",
        label="Uniform transverse flux",
    )
    # Mark the localised transverse excitation.
    axes[1].plot(
        positions,
        np.asarray(volumes)[:, 1],
        "s--",
        color="#be6244",
        label="Central excitation",
    )
    # Label the volume profile and the shared position axis.
    axes[1].set(xlabel="Radial vertex", ylabel="Volume", xticks=positions)
    # Keep the legend clear of the peak.
    axes[1].legend(frameon=False, loc="upper right", fontsize=9)
    # Write the comparison to the working directory.
    figure.savefig("radial_geometry.png", dpi=180)
    # Release the figure after export.
    plt.close(figure)
    # Report the central enhancement as a ratio.
    print(
        f"Central volume ratio = {volumes[3][1] / volumes[3][0]:.2f}   figure saved to radial_geometry.png"
    )


if __name__ == "__main__":
    main()
